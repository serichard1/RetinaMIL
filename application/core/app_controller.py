import json
import re
import shutil
from pathlib import Path

from .analysis_service import AnalysisResult, AnalysisService
from .app_model import AppState
from .i18n import tr
from .result_catalog import csv_rows_to_panel_data, read_results_csv_rows, rewrite_results_csv, set_thresholds
from .image_services import (
    IMAGE_EXTS,
    filter_oct_images,
    natural_key,
    find_matching_cfp_for_oct_folder,
    find_matching_oct_folder_for_cfp,
    resolve_images_from_path,
)

RESULTS_FILE_NAME = "results.csv"
ATTENTION_FILE_NAME = "patches.json"  # cartes d'attention, par maladie


class ProjectLoadData:
    def __init__(self, project_dir, panel_data, fundus_path, oct_images, exam_id=""):
        self.project_dir = project_dir
        self.panel_data = panel_data
        self.fundus_path = fundus_path
        self.oct_images = oct_images
        self.exam_id = exam_id


class ImportImageData:
    def __init__(self, fundus_path, oct_dir, oct_images):
        self.fundus_path = fundus_path
        self.oct_dir = oct_dir
        self.oct_images = oct_images


class ImportOctData:
    def __init__(self, oct_dir, oct_images, fundus_path):
        self.oct_dir = oct_dir
        self.oct_images = oct_images
        self.fundus_path = fundus_path


class DetachedViewerData:
    def __init__(self, images, index, image_kinds, cell_colors):
        self.images = images
        self.index = index
        self.image_kinds = image_kinds
        self.cell_colors = cell_colors


class AppController:
    """Contrôleur métier qui orchestre les cas d'usage sans dépendre directement de Qt."""

    def __init__(self, state, analysis_service=None):
        """Initialise le contrôleur avec l'état applicatif et le service d'analyse (créé par défaut si absent)."""
        self.state = state
        self.analysis_service = analysis_service or AnalysisService()

    # on considère Un "projet" comme un dossier contenant autant d'examens que voulu (patients, yeux, visites):
    #   <projet>/results.csv            une ligne par examen
    #   <projet>/<examen>/image/        le fond d'oeil, et image/oct/ les coupes OCT
    #   <projet>/<examen>/patches.json  les cartes d'attention

    def new_project(self, project_dir):
        """Démarre un projet dans `project_dir` (créé si besoin): chaque analyse y est enregistrée.
        Retourne le nombre d'examens déjà enregistrés dans ce dossier (ils sont conservés)."""
        project_dir.mkdir(parents=True, exist_ok=True)
        self.state.clear_results()
        self.state.project_dir = project_dir
        return len(self.project_exams(project_dir))

    def project_exams(self, project_dir=None):
        """Identifiants des examens enregistrés dans le projet (le projet courant par défaut)."""
        project_dir = project_dir or self.state.project_dir
        if not project_dir:
            return []
        rows = read_results_csv_rows(Path(project_dir) / RESULTS_FILE_NAME)
        return [row.get("image_id", "") for row in rows]

    def exam_id(self, *, fundus_path, oct_images):
        """Identifiant de l'examen formé par ces images (nom du fond d'oeil, sinon du dossier OCT)."""
        return self._resolve_primary_image_id(fundus_path=fundus_path, oct_images=oct_images)

    def clear_workspace_state(self):
        """Efface tous les résultats de l'espace de travail courant."""
        self.state.clear_results()

    def run_analysis(self, *, fundus_path, oct_images, on_progress=None):
        image_name = self._resolve_primary_image_id(
            fundus_path=fundus_path, oct_images=oct_images
        )
        patient_id, dataset = self._parse_image_metadata(image_name)
        result = self.analysis_service.run(
            image_id=image_name,
            fundus_path=fundus_path,
            oct_images=list(oct_images),
            dataset=dataset,
            patient_id=patient_id,
            on_progress=on_progress,
        )

        self.state.last_attention = dict(result.attention)
        self.state.last_results_csv_path = result.csv_path
        self.state.last_results_rows = [result.row]
        if self.state.project_dir:
            self.save_project(out_dir=self.state.project_dir, fundus_path=fundus_path, oct_images=oct_images)
            result.csv_path = self.state.last_results_csv_path
        return result

    def show_partial_result(self, result):
        self.state.last_attention = dict(result.attention)
        self.state.last_results_rows = [result.row]

    def _resolve_primary_image_id(self, *, fundus_path, oct_images):
        """Détermine l'identifiant principal de l'examen à partir du fond d'oeil, sinon de la première coupe OCT."""
        if fundus_path:
            return Path(fundus_path).stem

        if oct_images:  # nom du dossier OCT (les coupes s'appellent img_0, img_1, ...)
            return Path(oct_images[0]).parent.name

        raise ValueError("At least one modality is required")

    def _parse_image_metadata(self, image_name):
        """Extrait (patient_id, dataset) du nom d'image au format `patient-dataset-...` ; valeurs par défaut sinon."""
        parts = [part for part in image_name.split("-") if part]
        if len(parts) >= 2:
            return parts[0], parts[1]
        if parts:
            return parts[0], "LOCAL"
        return image_name, "LOCAL"

    def load_project(self, project_dir, exam_id=None):
        results_csv = project_dir / RESULTS_FILE_NAME
        rows = read_results_csv_rows(results_csv)
        if not rows:
            raise FileNotFoundError(
                tr("Le fichier {name} est introuvable dans ce dossier.").format(name=RESULTS_FILE_NAME)
            )
        row = next((r for r in rows if r.get("image_id") == exam_id), rows[-1])
        exam_dir = project_dir / _exam_folder(row.get("image_id", ""))
        if not exam_dir.is_dir():
            exam_dir = project_dir
        image_dir = exam_dir / "image"
        oct_dir = image_dir / "oct"

        panel_data = csv_rows_to_panel_data([row])
        self.state.last_results_csv_path = results_csv
        self.state.last_results_rows = [row]

        fundus_path = self._find_first_image(image_dir, exclude_dir=oct_dir)
        oct_images = [str(p) for p in self._collect_images(oct_dir)]

        attention_file = exam_dir / ATTENTION_FILE_NAME
        self.state.last_attention = {}
        if attention_file.exists():
            with open(attention_file, "r", encoding="utf-8") as fh:
                self.state.last_attention = _attention_from_json(json.load(fh))
        self.state.project_dir = project_dir

        if fundus_path:
            fundus_path = str(fundus_path)
        else:
            fundus_path = None
        return ProjectLoadData(
            project_dir=project_dir,
            panel_data=panel_data,
            fundus_path=fundus_path,
            oct_images=oct_images,
            exam_id=row.get("image_id", ""),
        )

    def save_project(self, *, out_dir, fundus_path, oct_images):
        """Enregistre l'examen courant dans le projet `out_dir`, qui devient le projet courant: sa ligne
        dans results.csv (remplacée s'il y était déjà, ajoutée sinon), ses images (<examen>/image/ et
        image/oct/) et ses cartes d'attention (<examen>/patches.json). Les autres examens sont conservés."""
        if not self.state.last_results_rows:
            raise ValueError(tr("Lancez l'analyse avant de sauvegarder."))

        out_dir.mkdir(parents=True, exist_ok=True)
        results_csv = out_dir / RESULTS_FILE_NAME
        row = self.state.last_results_rows[0]
        rows = read_results_csv_rows(results_csv)
        same = [i for i, r in enumerate(rows) if r.get("image_id") == row.get("image_id")]
        if same:
            rows[same[0]] = row
        else:
            rows.append(row)
        rewrite_results_csv(results_csv, rows)

        exam_dir = out_dir / _exam_folder(str(row.get("image_id", "")))
        image_dir = exam_dir / "image"
        oct_dir = image_dir / "oct"
        sources = [Path(p) for p in [fundus_path, *oct_images] if p and Path(p).exists()]
        if image_dir.exists() and not any(image_dir.resolve() in p.resolve().parents for p in sources):
            shutil.rmtree(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        oct_dir.mkdir(parents=True, exist_ok=True)

        if fundus_path:
            copies = [(Path(fundus_path), image_dir)]
        else:
            copies = []
        copies += [(Path(img), oct_dir) for img in oct_images]
        for src, folder in copies:
            if src.exists() and src.resolve() != (folder / src.name).resolve():
                shutil.copy2(src, folder / src.name)

        with open(exam_dir / ATTENTION_FILE_NAME, "w", encoding="utf-8") as fh:
            json.dump(_attention_to_json(self.state.last_attention), fh)
        self.state.project_dir = out_dir
        self.state.last_results_csv_path = results_csv

    def apply_thresholds(self, thresholds):
        """Applique de nouveaux seuils de décision et réécrit le CSV de résultats (tous les examens du projet)."""
        set_thresholds(thresholds)
        if self.state.last_results_csv_path and Path(self.state.last_results_csv_path).exists():
            rewrite_results_csv(
                self.state.last_results_csv_path,
                read_results_csv_rows(self.state.last_results_csv_path),
                thresholds,
            )

    def import_fundus_image(self, fundus_path):
        """Importe un fond d'oeil et recherche automatiquement le dossier OCT associé."""
        oct_dir, oct_images = find_matching_oct_folder_for_cfp(fundus_path)
        return ImportImageData(
            fundus_path=fundus_path,
            oct_dir=oct_dir,
            oct_images=oct_images,
        )

    def import_oct_directory(self, directory):
        """Importe un dossier OCT et recherche automatiquement le fond d'oeil associé."""
        oct_images = filter_oct_images(resolve_images_from_path(directory))
        fundus_path, _ = find_matching_cfp_for_oct_folder(directory)
        return ImportOctData(
            oct_dir=directory,
            oct_images=oct_images,
            fundus_path=fundus_path,
        )

    def import_gallery_from_dir(self, directory):
        """Retourne la liste des images OCT exploitables d'un dossier."""
        return filter_oct_images(resolve_images_from_path(directory))

    def has_results(self):
        """Indique si des résultats d'analyse existent dans l'état courant."""
        return self.state.has_results

    def can_save_results(self):
        """Indique si les résultats courants sont sauvegardables (CSV présent sur disque)."""
        return bool(self.state.last_results_csv_path and self.state.has_saved_results)

    def push_undo_fundus_reset(self, path):
        """Empile le chemin du fond d'oeil retiré pour permettre l'annulation (Ctrl+Z)."""
        if path:
            self.state.undo_fundus_reset_stack.append(path)

    def pop_undo_fundus_reset(self):
        """Dépile et retourne le dernier fond d'oeil retiré, ou None si la pile est vide."""
        if not self.state.undo_fundus_reset_stack:
            return None
        return self.state.undo_fundus_reset_stack.pop()

    @property
    def can_undo(self):
        """Indique si une annulation de suppression de fond d'oeil est possible."""
        return bool(self.state.undo_fundus_reset_stack)

    def should_prompt_unsaved(self):
        """Indique s'il faut avertir l'utilisateur de résultats non sauvegardés avant une action destructive."""
        return self.state.has_results and not self.state.has_saved_results

    def prepare_detached_viewer(
        self,
        *,
        fundus_path,
        fundus_colors,
        oct_images,
        oct_colors,
        requested_images=None,
        requested_index=0,
    ):
        """Prépare les données (images, index, types, couleurs) pour la fenêtre de visualisation détachée."""
        if requested_images:
            images = list(requested_images)
            index = requested_index
        elif fundus_path:
            images = [fundus_path] + list(oct_images)
            index = 0
        else:
            images = list(oct_images)
            if images:
                index = min(requested_index, max(0, len(images) - 1))
            else:
                index = 0

        if fundus_path and images and images[0] == fundus_path:
            image_kinds = ["fundus"] + ["oct"] * max(0, len(images) - 1)
            cell_colors = [dict(fundus_colors)]
            for i in range(len(images) - 1):
                cell_colors.append(dict(oct_colors.get(i, {})))
        else:
            image_kinds = ["oct"] * len(images)
            cell_colors = [dict(oct_colors.get(i, {})) for i in range(len(images))]

        if images:
            index = max(0, min(index, len(images) - 1))
        else:
            index = 0
        return DetachedViewerData(
            images=images,
            index=index,
            image_kinds=image_kinds,
            cell_colors=cell_colors,
        )

    def _collect_images(self, folder):
        """Collecte récursivement les images OCT exploitables d'un dossier."""
        if not folder.exists() or not folder.is_dir():
            return []
        filtered = filter_oct_images(
            sorted(
                (str(p) for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                key=natural_key,
            )
        )
        return [Path(p) for p in filtered]

    def _find_first_image(self, folder, exclude_dir=None):
        """Retourne la première image d'un dossier (tri alphabétique), en excluant éventuellement un sous-dossier."""
        if not folder.exists() or not folder.is_dir():
            return None

        excluded_root = None
        if exclude_dir:
            try:
                excluded_root = exclude_dir.resolve()
            except FileNotFoundError:
                excluded_root = None

        for p in sorted(folder.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            if excluded_root:
                try:
                    if excluded_root in p.resolve().parents:
                        continue
                except FileNotFoundError:
                    pass
            return p
        return None


def _attention_to_json(attention):
    """Cartes d'attention -> JSON: {maladie: {"fundus": [[ligne, col, contribution, poids], ...],
    "oct": {"<index de la coupe>": [[ligne, col, contribution, poids], ...]}, "offset": ...}}."""

    def cells(values):
        return [[row, col, value, weight] for (row, col), (value, weight) in values.items()]

    return {
        disease: {
            "fundus": cells(item["fundus"]),
            "oct": {str(index): cells(values) for index, values in item["oct"].items()},
            "offset": item["offset"],
        }
        for disease, item in attention.items()
    }


def _attention_from_json(data):
    """Inverse de `_attention_to_json`."""

    def cells(rows):
        return {(int(row), int(col)): (float(value), float(weight)) for row, col, value, weight in rows}

    return {
        disease: {
            "fundus": cells(item.get("fundus", [])),
            "oct": {int(index): cells(rows) for index, rows in item.get("oct", {}).items()},
            "offset": float(item.get("offset", 0.0)),
        }
        for disease, item in data.items()
    }


def _exam_folder(exam_id):
    """Nom du sous-dossier d'un examen dans le projet (caractères sûrs pour le système de fichiers)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", exam_id) or "examen"
