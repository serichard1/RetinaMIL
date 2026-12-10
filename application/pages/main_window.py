import logging
from functools import partial
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, Qt, QThread, QTranslator, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
)

import config

from .detached_viewer import DetachedViewerWindow
from .home_page import HomePage
from .interface import Interface
from .results_panel import ResultsPanel
from ..components.image_viewer import ImageViewerWidget
from ..core.analysis_service import attention_colors
from ..core.app_controller import AppController
from ..core.app_model import AppState
from ..core.i18n import LANGUAGES, language, set_language, tr
from ..core.result_catalog import (
    DISEASES,
    DISEASE_LABELS,
    DEFAULT_THRESHOLDS,
    apply_saved_thresholds,
    filter_panel_data_by_modalities,
    get_thresholds,
    refresh_disease_labels,
    row_to_panel_data,
)
from ..core.image_services import IMAGE_EXTS
from ..styles.colors import C
from ..styles.theme import GLOBAL_QSS

logger = logging.getLogger(__name__)

PROJECT_DIR_NAME = "analyse_export"

# dossier du terminal au lancement de l'application: tous les explorateurs de fichiers
# s'ouvrent dans ce dossier
LAUNCH_DIR = str(Path.cwd())


def install_qt_translations(lang):
    """Traduit aussi les textes fournis par Qt (boutons Oui / Non / Annuler des dialogues standard)."""
    app = QApplication.instance()
    old = getattr(app, "_qt_translator", None)
    if old:
        app.removeTranslator(old)
    translator = QTranslator(app)
    if translator.load(f"qtbase_{lang}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)
    app._qt_translator = translator


class _AnalysisThread(QThread):
    """Permet de conserver l'interface active lorsque le modèle est en train de tourner en tâche de fond"""

    progress = Signal(object)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self._job = job

    def run(self):
        try:
            self.succeeded.emit(self._job(self.progress.emit))
        except Exception as exc:  # affiché à l'utilisateur par la fenêtre principale
            logger.exception("Échec de l'analyse")
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        """Fenêtre principale: initialise l'état, le contrôleur, l'interface et le menu."""
        super().__init__()
        self.resize(1100, 700)
        self.setMinimumSize(800, 500)
        self.setStyleSheet(GLOBAL_QSS)

        self._model = AppState()
        self._controller = AppController(self._model)
        self._analysis_thread = None
        self._analysed_modalities = (False, False)
        self._running = False
        self._attention_visible = True
        apply_saved_thresholds()

        self._busy = QProgressBar()
        self._busy.setRange(0, 0)
        self._busy.setMaximumWidth(160)
        self._busy.hide()
        self.statusBar().addPermanentWidget(self._busy)
        install_qt_translations(language())

        self._build_ui()

    def _build_ui(self):
        """(Re)construit les widgets et les menus"""
        refresh_disease_labels()
        self._build_central()
        self.menuBar().clear()
        self._build_menu()
        self._update_undo_action()
        self._update_title()

    def _update_title(self):
        """Titre de la fenêtre: nom de l'application et du projet courant."""
        title = "RetinaMIL interface"
        if config.MODEL == "shared_retinamil":
            title += " (Shared RetinaMIL)"
        if self._model.project_dir:
            title += f": {self._model.project_dir.name}"
        self.setWindowTitle(title)

    def _build_central(self):
        """Construit le contenu central: page d'accueil et vue de travail (panneau de résultats + zones de dépôt)."""
        self.stack = QStackedWidget()

        self.home_page = HomePage(self.new_file, self.open_file)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setStyleSheet(f"""
            QSplitter::handle {{
                background: {C.BORDER};
                width: 1px;
            }}
        """)
        self.splitter.setHandleWidth(1)

        self.results_panel = ResultsPanel()
        self.interface = Interface()

        self.interface.fundus_drop.import_hook = self.import_cfp
        self.interface.gallery_drop.import_hook = self.import_oct
        self.interface.fundus_drop.open_viewer_hook = (
            self._open_detached_from_components
        )
        self.interface.gallery_drop.open_viewer_hook = (
            self._open_detached_from_components
        )

        self.interface.fundus_ready_changed.connect(self.results_panel.set_fundus_ready)
        self.interface.gallery_ready_changed.connect(
            self.results_panel.set_gallery_ready
        )
        self.results_panel.run_requested.connect(self.run_analysis)
        self.results_panel.disease_selected.connect(self.show_attention)
        self.interface.attention_toggled.connect(self._set_attention_visible)
        self.interface.attention_btn.setChecked(self._attention_visible)
        self.interface.fundus_drop.about_to_reset.connect(
            self._on_fundus_about_to_reset
        )

        self.splitter.addWidget(self.results_panel)
        self.splitter.addWidget(self.interface)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setSizes([380, 620])

        self.stack.addWidget(self.home_page)
        self.stack.addWidget(self.splitter)
        self.setCentralWidget(self.stack)
        self.stack.setCurrentWidget(self.home_page)

    def _build_menu(self):
        """Construit la barre de menus (Fichier, Édition, Affichage, Langue) et leurs actions."""
        file_menu = self.menuBar().addMenu(tr("&Fichier"))
        edit_menu = self.menuBar().addMenu(tr("&Édition"))
        view_menu = self.menuBar().addMenu(tr("&Affichage"))
        language_menu = self.menuBar().addMenu(tr("&Langue"))

        def act(label, slot, menu, shortcut=None, sep_after=False):
            """Crée une QAction, la relie au slot et l'ajoute au menu donné."""
            action = QAction(label, self)
            action.triggered.connect(slot)
            if shortcut:
                action.setShortcut(shortcut)
            menu.addAction(action)
            if sep_after:
                menu.addSeparator()
            return action

        act(tr("Nouveau projet..."), self.new_file, file_menu, "Ctrl+N")
        act(tr("Charger un projet existant..."), self.open_file, file_menu, "Ctrl+O")
        act(tr("Ouvrir un autre examen du projet..."), self.open_exam, file_menu, sep_after=True)
        act(tr("Enregistrer l'examen dans un autre projet..."), self.save_file, file_menu, "Ctrl+S", True)
        import_menu = file_menu.addMenu(tr("Importer des images..."))
        act(tr("Fond d'oeil (CFP)..."), self.import_from_cfp, import_menu, "Ctrl+I")
        act(tr("Dossier OCT..."), self.import_from_oct, import_menu)
        file_menu.addSeparator()
        preferences_menu = file_menu.addMenu(tr("Préférences"))
        act(tr("Seuils..."), self.edit_thresholds, preferences_menu)
        act(tr("Quitter"), self.close, file_menu, "Ctrl+Q")

        self._undo_action = act(tr("&Annuler"), self._undo, edit_menu, "Ctrl+Z")
        act(tr("Supprimer les données importées"), self.reset_data, edit_menu)
        act(tr("Afficher l'image dans une fenêtre détachée"), self._open_detached_viewer, view_menu)
        self._attention_action = QAction(tr("Afficher / masquer la carte d'attention"), self, checkable=True)
        self._attention_action.setChecked(self._attention_visible)
        self._attention_action.toggled.connect(self.interface.attention_btn.setChecked)
        self.interface.attention_btn.toggled.connect(self._attention_action.setChecked)
        view_menu.addAction(self._attention_action)
        self._grid_action = QAction(tr("Afficher la grille"), self, checkable=True)
        self._grid_action.toggled.connect(
            lambda v: ImageViewerWidget.set_group_grid(v, "main")
        )
        view_menu.addAction(self._grid_action)
        self._legend_action = QAction(tr("Afficher la légende"), self, checkable=True)
        self._legend_action.setChecked(True)
        self._legend_action.toggled.connect(self._set_legend)
        view_menu.addAction(self._legend_action)

        group = QActionGroup(self)
        for code, name in LANGUAGES.items():
            action = QAction(name, self, checkable=True)
            action.setChecked(code == language())
            action.triggered.connect(partial(self.set_language, code))
            group.addAction(action)
            language_menu.addAction(action)

    def set_language(self, lang):
        """Change la langue de l'interface: reconstruit les widgets puis réaffiche l'état courant."""
        if lang == language():
            return
        set_language(lang)
        install_qt_translations(lang)
        fundus = self.interface.fundus_drop.image_path
        oct_images = self.interface.gallery_drop.images
        on_home = self.stack.currentWidget() is self.home_page
        selected = self.results_panel.selected_disease
        grid, legend = self._grid_action.isChecked(), self._legend_action.isChecked()

        self.takeCentralWidget().deleteLater()
        self._build_ui()

        if fundus:
            self._show_fundus(fundus)
        if oct_images:
            self.interface.gallery_drop._show(oct_images)
        if self._model.has_results:
            self.results_panel.show_results(row_to_panel_data(self._model.last_results_rows[0]))
            self.show_attention(selected)
        self._grid_action.setChecked(grid)
        self._legend_action.setChecked(legend)
        if not on_home:
            self.show_interface()

    def new_file(self):
        """Crée un nouveau projet: choix (obligatoire) du dossier où seront enregistrés les résultats."""
        if not self._confirm_if_unsaved(
            tr("Nouveau projet"),
            tr("Les résultats en cours ne sont pas sauvegardés et seront perdus. Continuer ?"),
        ):
            return
        if not self._choose_project_dir():
            return

        self._controller.clear_workspace_state()
        self.interface.fundus_drop.reset_without_history()
        self.interface.gallery_drop.reset()
        self.results_panel.reset()
        self.show_interface()

    def _choose_project_dir(self):
        dirname = QFileDialog.getExistingDirectory(
            self, tr("Choisir (ou créer) le dossier du projet"), LAUNCH_DIR
        )
        if not dirname:
            return False
        existing = self._controller.new_project(Path(dirname))
        self._update_title()
        if existing:
            QMessageBox.information(
                self,
                tr("Nouveau projet"),
                tr("Ce dossier contient déjà un projet ({n} examen(s)): les nouveaux examens y seront ajoutés. "
                   "Utilisez \"Charger un projet existant\" pour revoir les examens enregistrés.").format(n=existing),
            )
        self.statusBar().showMessage(tr("Projet: {path}").format(path=dirname))
        return True

    def show_interface(self):
        """Affiche la vue de travail (zones de dépôt + résultats)."""
        self.stack.setCurrentWidget(self.splitter)

    def show_home(self):
        """Affiche la page d'accueil."""
        self.stack.setCurrentWidget(self.home_page)

    @Slot()
    def open_file(self):
        """Ouvre un dossier de projet sauvegardé et restaure images, résultats et cartes d'attention."""
        dirname = QFileDialog.getExistingDirectory(
            self, tr("Charger un projet existant"), LAUNCH_DIR
        )
        if dirname:
            self._open_project(Path(dirname))

    @Slot()
    def open_exam(self):
        """Affiche un autre examen du projet courant."""
        if self._model.project_dir is None:
            QMessageBox.information(self, tr("Aucun projet"), tr("Créez ou chargez d'abord un projet."))
            return
        self._open_project(self._model.project_dir)

    def _open_project(self, project_dir):
        """Charge un examen du projet: choisi dans la liste s'il y en a plusieurs."""
        exams = self._controller.project_exams(project_dir)
        exam_id = None
        if len(exams) > 1:
            exam_id = self._choose_exam(exams)
            if exam_id is None:
                return
        try:
            loaded = self._controller.load_project(project_dir, exam_id)
        except FileNotFoundError as exc:
            QMessageBox.warning(self, tr("Dossier invalide"), str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(
                self, tr("Erreur"), tr("Impossible d'ouvrir le dossier: {error}").format(error=exc)
            )
            return

        panel_data = filter_panel_data_by_modalities(
            loaded.panel_data,
            has_fundus=bool(loaded.fundus_path),
            has_gallery=bool(loaded.oct_images),
        )
        self.results_panel.show_results(panel_data)
        self.show_interface()

        if loaded.fundus_path:
            self._show_fundus(loaded.fundus_path)
        else:
            self.interface.fundus_drop.reset()

        if loaded.oct_images:
            self.interface.gallery_drop._show(loaded.oct_images)
        else:
            self.interface.gallery_drop.reset()

        self.show_attention(self._default_label(panel_data))
        self._update_title()
        self.statusBar().showMessage(
            tr("Projet {project}: examen {exam}").format(project=loaded.project_dir.name, exam=loaded.exam_id)
        )

    def _choose_exam(self, exams):
        """Choix d'un examen du projet (le dernier enregistré par défaut) ; None si annulé."""
        exam, ok = QInputDialog.getItem(
            self, tr("Examens du projet"), tr("Examen à afficher:"), exams, len(exams) - 1, False
        )
        if ok:
            return exam
        else:
            return None

    @Slot()
    def save_file(self):
        """Sauvegarde une copie du projet courant (CSV, images, patches.json) dans le dossier choisi."""
        if not self._controller.can_save_results():
            QMessageBox.information(
                self,
                tr("Aucun résultat"),
                tr("Lancez l'analyse avant de sauvegarder."),
            )
            return

        fundus_path = self.interface.fundus_drop.image_path
        oct_images = self.interface.gallery_drop.images
        if not fundus_path and not oct_images:
            QMessageBox.warning(
                self,
                tr("Données incomplètes"),
                tr("Chargez au moins une modalité avant de sauvegarder."),
            )
            return

        default_target = str(Path(LAUNCH_DIR) / PROJECT_DIR_NAME)
        target, _ = QFileDialog.getSaveFileName(
            self,
            tr("Enregistrer l'examen dans un autre projet (dossier)"),
            default_target,
            tr("Dossier (*)"),
        )
        if not target:
            return

        try:
            self._controller.save_project(
                out_dir=Path(target),
                fundus_path=fundus_path,
                oct_images=list(oct_images),
            )
        except ValueError as exc:
            QMessageBox.information(self, tr("Aucun résultat"), str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, tr("Erreur"), tr("Échec de la sauvegarde: {error}").format(error=exc))
            return

        self._update_title()
        self.statusBar().showMessage(tr("Projet sauvegardé: {path}").format(path=target))

    @Slot()
    def run_analysis(self):
        """Lance l'analyse sur les modalités sélectionnées, dans un thread (l'interface reste réactive)."""
        use_fundus, use_gallery = self.results_panel.selected_modalities()
        if use_fundus:
            fundus_path = self.interface.fundus_drop.image_path
        else:
            fundus_path = None
        if use_gallery:
            oct_images = list(self.interface.gallery_drop.images)
        else:
            oct_images = []
        if not fundus_path and not oct_images:
            QMessageBox.warning(
                self,
                tr("Données manquantes"),
                tr("Sélectionnez au moins une modalité avant de lancer l'analyse."),
            )
            return
        if self._model.project_dir is None and not self._choose_project_dir():
            return
        exam = self._controller.exam_id(fundus_path=fundus_path, oct_images=oct_images)
        if exam in self._controller.project_exams() and not self._confirm(
            tr("Examen déjà analysé"),
            tr("L'examen {exam} a déjà été analysé dans ce projet. Remplacer ses résultats ?").format(exam=exam),
        ):
            return

        self._analysed_modalities = (bool(fundus_path), bool(oct_images))
        self._set_busy(True)
        self.results_panel.show_results({})
        self.results_panel.set_selected_disease(None)
        self.statusBar().showMessage(tr("Analyse RetinaMIL en cours…"))

        def job(on_progress):
            return self._controller.run_analysis(fundus_path=fundus_path,
                                                 oct_images=oct_images,
                                                 on_progress=on_progress)

        self._analysis_thread = _AnalysisThread(job, self)
        self._analysis_thread.progress.connect(self._on_analysis_progress)
        self._analysis_thread.succeeded.connect(self._on_analysis_succeeded)
        self._analysis_thread.failed.connect(self._on_analysis_failed)
        self._analysis_thread.finished.connect(partial(self._set_busy, False))
        self._analysis_thread.start()

    def _display_result(self, result):
        """Affiche un résultat (provisoire ou final): les lignes sont créées au premier résultat,
        puis mises à jour sur place ; la carte affichée suit le résultat."""
        has_fundus, has_gallery = self._analysed_modalities
        panel_data = filter_panel_data_by_modalities(
            row_to_panel_data(result.row), has_fundus=has_fundus, has_gallery=has_gallery
        )
        selected = self.results_panel.selected_disease
        if selected in panel_data:
            self.results_panel.update_probabilities(panel_data)
            self.show_attention(selected)
        else:
            self.results_panel.show_results(panel_data)
            self.show_attention(self._default_label(panel_data))

    @Slot(object)
    def _on_analysis_progress(self, result):
        """Résultat provisoire: sans augmentation d'abord, puis affiné à chaque lot de copies augmentées."""
        self._controller.show_partial_result(result)
        self._display_result(result)
        done, total = result.progress
        self._busy.setRange(0, total)
        self._busy.setValue(done)
        self.statusBar().showMessage(
            tr("Résultat provisoire, affinage en cours ({done}/{total} copies augmentées): "
               "les valeurs peuvent encore changer légèrement").format(done=done, total=total)
        )

    @Slot(object)
    def _on_analysis_succeeded(self, result):
        """Affiche le résultat final (enregistré dans le projet)."""
        self._display_result(result)
        self.statusBar().showMessage(tr("Analyse terminée: {path}").format(path=result.csv_path))

    @Slot(str)
    def _on_analysis_failed(self, error):
        self.statusBar().clearMessage()
        QMessageBox.critical(self, tr("Erreur"), tr("Échec de l'analyse: {error}").format(error=error))

    def _set_busy(self, busy):
        """Pendant l'analyse: menus, imports et lancement bloqués, indicateur de progression affiché.
        Les résultats provisoires et les images restent consultables."""
        self._running = busy
        self.menuBar().setEnabled(not busy)
        self.interface.fundus_drop.reset_btn.setEnabled(not busy)
        self.interface.gallery_drop.reset_btn.setEnabled(not busy)
        self._busy.setRange(0, 0)  # durée inconnue jusqu'au premier résultat
        self._busy.setVisible(busy)
        if busy:
            self.results_panel.run_btn.setEnabled(False)
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        else:
            self.results_panel.run_btn.setEnabled(any(self.results_panel.selected_modalities()))
            QApplication.restoreOverrideCursor()

    def _enable_ready_modalities(self):
        """Après la remise à zéro du panneau de résultats: modalités chargées à nouveau disponibles."""
        self.results_panel.set_fundus_ready(self.interface.fundus_drop.is_ready)
        self.results_panel.set_gallery_ready(self.interface.gallery_drop.is_ready)

    def closeEvent(self, event):
        """Attend la fin d'une analyse en cours avant de fermer."""
        if self._analysis_thread and self._analysis_thread.isRunning():
            self._analysis_thread.wait()
        super().closeEvent(event)

    def _default_label(self, panel_data):
        """Maladie affichée par défaut: la première de la liste des résultats."""
        return next(iter(panel_data), None)

    @Slot(str)
    def show_attention(self, label):
        """Affiche sur les images la carte d'attention de `label` (si le bouton "Carte d'attention" est actif)."""
        self.results_panel.set_selected_disease(label)
        if label:
            attention = self._model.last_attention.get(label)
        else:
            attention = None
        fundus_colors = {}
        oct_colors = {}
        if attention and self._attention_visible:
            fundus_colors, oct_colors = attention_colors(attention, get_thresholds()[label])

        self.interface.fundus_drop.set_patch_selections(list(fundus_colors), fundus_colors)
        n_slices = len(self.interface.gallery_drop.images)
        self.interface.gallery_drop.set_patch_selections(
            [list(oct_colors.get(i, {})) for i in range(n_slices)],
            [oct_colors.get(i, {}) for i in range(n_slices)],
        )
        if attention and self._attention_visible:
            self.statusBar().showMessage(
                tr("Carte d'attention: {name}, bleu = en faveur, jaune = en défaveur").format(
                    name=DISEASE_LABELS.get(label, label)
                )
            )

    def _set_attention_visible(self, visible):
        """Bouton "Carte d'attention": affiche ou masque la carte de la maladie sélectionnée."""
        self._attention_visible = visible
        self.show_attention(self.results_panel.selected_disease)

    def reset_data(self):
        """Vide les images et résultats après confirmation si nécessaire."""
        if not self._confirm_if_unsaved(
            tr("Réinitialiser"),
            tr("Les résultats en cours ne sont pas sauvegardés et seront perdus. Continuer ?"),
        ):
            return

        self.interface.reset()
        self.results_panel.reset()
        self._controller.clear_workspace_state()
        self.statusBar().showMessage(tr("Données réinitialisées"))

    def _set_legend(self, visible):
        """Affiche/masque la légende et synchronise l'état de l'action de menu."""
        self.results_panel.set_legend_visible(visible)
        if (
            hasattr(self, "_legend_action")
            and self._legend_action.isChecked() != visible
        ):
            self._legend_action.blockSignals(True)
            self._legend_action.setChecked(visible)
            self._legend_action.blockSignals(False)

    def _on_fundus_about_to_reset(self, path):
        """Empile le fond d'oeil sur le point d'être retiré pour permettre l'annulation."""
        self._controller.push_undo_fundus_reset(path)
        self._update_undo_action()

    def _undo(self):
        """Restaure le dernier fond d'oeil retiré (Ctrl+Z)."""
        path = self._controller.pop_undo_fundus_reset()
        if not path:
            return

        restored = self.interface.fundus_drop.restore_image(path)
        if restored:
            self.statusBar().showMessage(tr("Image restaurée (Annuler)"))
        self._update_undo_action()

    def _update_undo_action(self):
        """Active/désactive l'action Annuler selon l'état de la pile."""
        if hasattr(self, "_undo_action"):
            self._undo_action.setEnabled(self._controller.can_undo)

    def _confirm_if_unsaved(self, title, text):
        """Demande confirmation si des résultats non sauvegardés seraient perdus."""
        if not self._controller.should_prompt_unsaved():
            return True
        return self._confirm(title, text)

    def _confirm(self, title, text):
        """Affiche une confirmation (Oui/Non) centrée sur la fenêtre."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.No)
        msg.setWindowModality(Qt.WindowModal)
        msg.show()
        QApplication.processEvents()
        try:
            parent_geom = self.geometry()
            box_geom = msg.frameGeometry()
            x = parent_geom.x() + (parent_geom.width() - box_geom.width()) // 2
            y = parent_geom.y() + (parent_geom.height() - box_geom.height()) // 2
            msg.move(max(0, x), max(0, y))
        except Exception:
            pass
        res = msg.exec()
        return res == QMessageBox.Yes

    def _choice(self, title, text, choices):
        """Question à plusieurs boutons ({clé: texte du bouton})"""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Question)
        msg.setWindowTitle(title)
        msg.setText(text)
        buttons = {}
        for key, label in choices.items():
            button = msg.addButton(label, QMessageBox.ButtonRole.ActionRole)
            buttons[button] = key
        msg.setDefaultButton(next(iter(buttons)))
        msg.exec()
        return buttons.get(msg.clickedButton(), list(choices)[-1])

    @Slot()
    def edit_thresholds(self):
        """Ouvre le dialogue d'édition des seuils et applique les nouvelles valeurs."""
        dialog = ThresholdsDialog(get_thresholds(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        thresholds = dialog.values()
        self._controller.apply_thresholds(thresholds)
        self.results_panel.update_thresholds(thresholds)
        self.show_attention(self.results_panel.selected_disease)
        self.statusBar().showMessage(tr("Seuils mis à jour"))

    @Slot()
    def _open_detached_viewer(self):
        """Ouvre la fenêtre de visualisation détachée sur le fond d'oeil + coupes OCT chargés."""
        fundus = self.interface.fundus_drop.image_path
        if not fundus and not self.interface.gallery_drop.images:
            QMessageBox.information(
                self, tr("Aucune image"), tr("Aucune image chargée à visualiser.")
            )
            return
        payload = self._controller.prepare_detached_viewer(
            fundus_path=fundus,
            fundus_colors=dict(self.interface.fundus_drop.grid_cell_colors),
            oct_images=list(self.interface.gallery_drop.images),
            oct_colors=self.interface.gallery_drop.grid_cell_colors,
        )
        self._show_detached_viewer_payload(
            payload.images, payload.index, payload.image_kinds, payload.cell_colors
        )

    def _open_detached_from_components(self, images, index, image_kinds, cell_colors):
        """Ouvre la fenêtre détachée à la demande d'une zone de dépôt (clic droit sur une image)."""
        _ = image_kinds
        _ = cell_colors
        payload = self._controller.prepare_detached_viewer(
            fundus_path=self.interface.fundus_drop.image_path,
            fundus_colors=dict(self.interface.fundus_drop.grid_cell_colors),
            oct_images=list(self.interface.gallery_drop.images),
            oct_colors=self.interface.gallery_drop.grid_cell_colors,
            requested_images=list(images),
            requested_index=index,
        )
        self._show_detached_viewer_payload(
            payload.images,
            payload.index,
            payload.image_kinds,
            payload.cell_colors,
        )

    def _show_detached_viewer_payload(self, images, index, image_kinds, cell_colors):
        """Instancie et affiche la fenêtre de visualisation détachée avec les données préparées."""
        win = DetachedViewerWindow(
            images,
            index,
            image_kinds=image_kinds,
            cell_colors=cell_colors,
        )
        win.show()

    # ------------------------------------------------------------------ import
    #
    # Un seul examen (un oeil, une visite) est chargé à la fois:
    # 1. importer une image (menu ou glisser-déposer) remplace l'examen chargé, après confirmation ;
    # 2. l'autre modalité du même examen est cherchée d'après le nom (image_services.py):
    #    si elle est trouvée, elle est proposée à l'utiliseur, sinon, celui-ci peut la choisir à la main ou continuer
    #    avec une seule modalité.

    @Slot()
    def import_from_cfp(self):
        """Importe un fond d'oeil choisi dans un dialogue de fichier."""
        filename = self._ask_cfp_file(tr("Importer un fond d'oeil"))
        if filename:
            self.import_cfp(filename)

    @Slot()
    def import_from_oct(self):
        """Importe un dossier OCT choisi dans un dialogue."""
        dirname = self._ask_oct_dir(tr("Importer un dossier OCT"))
        if dirname:
            self.import_oct(dirname)

    def import_cfp(self, path):
        """Nouvel examen à partir d'un fond d'oeil, puis recherche du dossier OCT associé."""
        if self._running:
            self.statusBar().showMessage(tr("Analyse en cours: import impossible pour le moment."))
            return
        target = Path(path)
        if target.suffix.lower() not in IMAGE_EXTS:
            QMessageBox.warning(
                self,
                tr("Type non pris en charge"),
                tr("Sélectionnez une image de fond d'oeil."),
            )
            return
        self.show_interface()
        mode = self._start_new_exam("cfp")
        if mode is None:
            return
        self._show_fundus(str(target))
        if mode == "add":
            self._show_import_status()
            return

        imported = self._controller.import_fundus_image(str(target))
        if imported.oct_images:
            text = tr("Un dossier OCT correspondant à ce fond d'oeil a été trouvé:\n{path}\n({n} coupes)").format(
                path=imported.oct_dir, n=len(imported.oct_images)
            )
            choices = {"load": tr("Charger cet OCT"), "choose": tr("Choisir un autre dossier…"),
                       "skip": tr("Continuer sans OCT")}
        else:
            text = tr("Aucun dossier OCT correspondant à ce fond d'oeil n'a été trouvé.\n(Recherché: un dossier "
                      "\"{stem}\" à côté de l'image, ou dans un dossier OCT/ voisin.)").format(stem=target.stem)
            choices = {"choose": tr("Choisir le dossier OCT…"), "skip": tr("Continuer sans OCT")}

        choice = self._choice(tr("OCT du même examen"), text, choices)
        if choice == "load":
            self.interface.gallery_drop._show(imported.oct_images)
        elif choice == "choose":
            dirname = self._ask_oct_dir(tr("Dossier OCT du même examen"))
            if dirname:
                images = self._controller.import_gallery_from_dir(dirname)
            else:
                images = []
            if images:
                self.interface.gallery_drop._show(images)
        self._show_import_status()

    def import_oct(self, path):
        """Nouvel examen à partir d'un dossier OCT, puis recherche du fond d'oeil associé."""
        if self._running:
            self.statusBar().showMessage(tr("Analyse en cours: import impossible pour le moment."))
            return
        imported = self._controller.import_oct_directory(path)
        if not imported.oct_images:
            QMessageBox.critical(
                self,
                tr("Dossier OCT invalide"),
                tr("Aucune image OCT exploitable n'a été trouvée dans ce dossier."),
            )
            return
        self.show_interface()
        mode = self._start_new_exam("oct")
        if mode is None:
            return
        self.interface.gallery_drop._show(imported.oct_images)
        if mode == "add":
            self._show_import_status()
            return

        name = Path(path).name
        if imported.fundus_path:
            text = tr("Un fond d'oeil correspondant à ce dossier OCT a été trouvé:\n{path}").format(
                path=imported.fundus_path
            )
            choices = {"load": tr("Charger ce fond d'oeil"), "choose": tr("Choisir une autre image…"),
                       "skip": tr("Continuer sans fond d'oeil")}
        else:
            text = tr("Aucun fond d'oeil correspondant à ce dossier OCT n'a été trouvé.\n(Recherché: une image "
                      "\"{name}.*\" à côté du dossier, ou dans un dossier CFP/ voisin.)").format(name=name)
            choices = {"choose": tr("Choisir le fond d'oeil…"), "skip": tr("Continuer sans fond d'oeil")}

        choice = self._choice(tr("Fond d'oeil du même examen"), text, choices)
        if choice == "load":
            self._show_fundus(imported.fundus_path)
        elif choice == "choose":
            filename = self._ask_cfp_file(tr("Fond d'oeil du même examen"))
            if filename:
                self._show_fundus(filename)
        self._show_import_status()

    def _start_new_exam(self, modality):
        fundus = self.interface.fundus_drop.image_path
        oct_images = self.interface.gallery_drop.images
        if not fundus and not oct_images:
            return "new"
        if (modality == "cfp" and not fundus) or (modality == "oct" and not oct_images):
            if fundus:
                name = Path(fundus).stem
            else:
                name = Path(oct_images[0]).parent.name
            choice = self._choice(
                tr("Examen en cours"),
                tr("Un examen est chargé ({name}). Ajouter cette image à cet examen (même oeil, même visite), "
                   "ou commencer un nouvel examen ?").format(name=name),
                {"add": tr("Ajouter à l'examen en cours"),
                 "new": tr("Nouvel examen"),
                 "cancel": tr("Annuler")},
            )
            if choice == "cancel":
                return None
            if choice == "add":
                if self._controller.has_results():  # les résultats ne couvrent pas la nouvelle modalité
                    self._controller.clear_workspace_state()
                    self.results_panel.reset()
                    self._enable_ready_modalities()
                return "add"
        elif not self._confirm_replace_exam():
            return None
        self._controller.clear_workspace_state()
        self.interface.fundus_drop.reset_without_history()
        self.interface.gallery_drop.reset()
        self.results_panel.reset()
        self.results_panel.set_selected_disease(None)
        return "new"

    def _confirm_replace_exam(self):
        text = tr("Importer une nouvelle image remplace l'examen affiché (fond d'oeil, coupes OCT et résultats). Continuer ?")
        if self._controller.has_results():
            text += "\n\n" + tr("Ses résultats restent enregistrés dans le projet (Fichier › Ouvrir un autre examen du projet).")
        return self._confirm(tr("Nouvel examen"), text)

    def _show_fundus(self, path):
        self.interface.fundus_drop._set_image(path)
        self.interface.fundus_drop.image_changed.emit(path)

    def _show_import_status(self):
        fundus = self.interface.fundus_drop.image_path
        oct_images = self.interface.gallery_drop.images
        if fundus:
            parts = [Path(fundus).name]
        else:
            parts = []
        if oct_images:
            oct_name = Path(oct_images[0]).parent.name
            parts.append(tr("OCT {name} ({n} coupes)").format(name=oct_name, n=len(oct_images)))
        self.statusBar().showMessage(tr("Examen chargé: {parts}").format(parts=" + ".join(parts)))

    def _ask_cfp_file(self, title):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            title,
            LAUNCH_DIR,
            tr("Images (*.jpg *.jpeg *.png *.gif *.bmp *.webp *.tif *.tiff);;Tous les fichiers (*)"),
        )
        return filename

    def _ask_oct_dir(self, title):
        return QFileDialog.getExistingDirectory(self, title, LAUNCH_DIR)


class ThresholdsDialog(QDialog):
    def __init__(self, thresholds, parent=None):
        """Dialogue modal d'édition des seuils de décision (un spinbox par maladie)."""
        super().__init__(parent)
        self.setWindowTitle(tr("Seuils"))
        self.setModal(True)
        self.setMinimumWidth(620)
        self._defaults = dict(DEFAULT_THRESHOLDS)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        info = QLabel(tr("Régler les seuils utilisés pour les verdicts PRÉSENCE / ABSENCE. Valeurs par défaut: "
                         "indice de Youden sur le jeu de validation."))
        info.setWordWrap(True)
        root.addWidget(info)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(10)

        self._spins = {}
        for disease in DISEASES:
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setDecimals(2)
            spin.setValue(thresholds.get(disease, 0.5))
            spin.setPrefix(" ")
            spin.setMinimumWidth(110)
            self._spins[disease] = spin
            form.addRow(DISEASE_LABELS.get(disease, disease), spin)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._reset_btn = buttons.addButton(tr("Réinitialiser"), QDialogButtonBox.ButtonRole.ResetRole)
        self._reset_btn.clicked.connect(self._reset_values)
        root.addWidget(buttons)

    def values(self):
        """Retourne les seuils saisis, indexés par label de maladie."""
        return {disease: spin.value() for disease, spin in self._spins.items()}

    def _reset_values(self):
        """Restaure les seuils d'origine (valeurs du CSV) dans les spinbox."""
        for disease, spin in self._spins.items():
            spin.setValue(self._defaults.get(disease, 0.5))
