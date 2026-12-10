"""L'interface est en français par défaut, puis traduite en anglais.
Toutes les string visibles par l'utilisateur ont été copiées ici.
On utilise la library i18n, qui s'utilise avec:
from ..core.i18n import tr
QLabel(tr("Fond d'oeil"))

Pour ajouter une nouvelle traduction, il suffit d'utiliser tr() dans le code,
puis de l'ajouter dans ce fichier dans le dictionnaire anglais EN.
"""


from .settings_store import load_settings, save_settings

LANGUAGES = {"fr": "Français", "en": "English"}
DEFAULT_LANGUAGE = "fr"

EN = {
    #--------------------------------------------
    #--------------------------------------------
    # Main window, menus
    "&Fichier": "&File",
    "&Édition": "&Edit",
    "&Affichage": "&View",
    "&Langue": "&Language",
    "Préférences": "Preferences",
    "Seuils...": "Thresholds...",
    "Quitter": "Quit",
    "&Annuler": "&Undo",
    "Annuler": "Cancel",
    "Supprimer les données importées": "Remove imported data",
    "Afficher la grille": "Show grid",
    "Afficher la légende": "Show legend",
    #--------------------------------------------
    #--------------------------------------------
    # Menus (fichier, affichage)
    "Nouveau projet...": "New project...",
    "Charger un projet existant...": "Load an existing project...",
    "Charger un projet existant": "Load an existing project",
    "Ouvrir un autre examen du projet...": "Open another examination from the project...",
    "Enregistrer l'examen dans un autre projet...": "Save the examination in another project...",
    "Enregistrer l'examen dans un autre projet (dossier)": "Save the examination in another project (folder)",
    "Importer des images...": "Import images...",
    "Fond d'oeil (CFP)...": "Fundus image (CFP)...",
    "Dossier OCT...": "OCT folder...",
    "Afficher l'image dans une fenêtre détachée": "Show the image in a separate window",
    "Afficher / masquer la carte d'attention": "Show / hide the attention map",
    #--------------------------------------------
    #--------------------------------------------
    # Projects with several examinations
    "Examens du projet": "Project examinations",
    "Examen à afficher:": "Examination to show:",
    "Aucun projet": "No project",
    "Créez ou chargez d'abord un projet.": "Create or load a project first.",
    "Projet {project}: examen {exam}": "Project {project}: examination {exam}",
    "Examen déjà analysé": "Examination already analysed",
    "L'examen {exam} a déjà été analysé dans ce projet. Remplacer ses résultats ?":
        "Examination {exam} was already analysed in this project. Replace its results ?",
    "Ce dossier contient déjà un projet ({n} examen(s)): les nouveaux examens y seront ajoutés. Utilisez \"Charger un projet existant\" pour revoir les examens enregistrés.":
        "This folder already contains a project ({n} examination(s)): the new examinations will be added to it. Use \"Load an existing project\" to review the saved examinations.",
    "Importer une nouvelle image remplace l'examen affiché (fond d'oeil, coupes OCT et résultats). Continuer ?":
        "Importing a new image replaces the examination shown (fundus image, B-scans and results). Continue ?",
    "Ses résultats restent enregistrés dans le projet (Fichier › Ouvrir un autre examen du projet).":
        "Its results stay saved in the project (File › Open another examination from the project).",
    #--------------------------------------------
    #--------------------------------------------
    # Projects
    "Nouveau projet": "New project",
    "Choisir (ou créer) le dossier du projet": "Choose (or create) the project folder",
    "Projet: {path}": "Project: {path}",
    "Dossier invalide": "Invalid folder",
    "Erreur": "Error",
    "Impossible d'ouvrir le dossier: {error}": "Cannot open the folder: {error}",
    "Le fichier {name} est introuvable dans ce dossier.": "The file {name} was not found in this folder.",
    "Aucun résultat": "No results",
    "Lancez l'analyse avant de sauvegarder.": "Run the analysis before saving.",
    "Données incomplètes": "Incomplete data",
    "Chargez au moins une modalité avant de sauvegarder.": "Load at least one modality before saving.",
    "Dossier (*)": "Folder (*)",
    "Échec de la sauvegarde: {error}": "Saving failed: {error}",
    "Projet sauvegardé: {path}": "Project saved: {path}",
    "Les résultats en cours ne sont pas sauvegardés et seront perdus. Continuer ?":
        "The current results are not saved and will be lost. Continue ?",
    "Réinitialiser": "Reset",
    "Données réinitialisées": "Data reset",
    "Image restaurée (Annuler)": "Image restored (Undo)",
    # Analysis
    "Données manquantes": "Missing data",
    "Sélectionnez au moins une modalité avant de lancer l'analyse.": "Select at least one modality before running the analysis.",
    "Analyse RetinaMIL en cours…": "RetinaMIL analysis running…",
    "Échec de l'analyse: {error}": "Analysis failed: {error}",
    "Analyse terminée: {path}": "Analysis complete: {path}",
    "Carte d'attention: {name}, bleu = en faveur, jaune = en défaveur":
        "Attention map: {name}, blue = in favour, yellow = against",
    "Poids RetinaMIL introuvables: {path}. Indiquez le dossier dans config.py (WEIGHTS_DIR).":
        "RetinaMIL weights not found: {path}. Set the folder in config.py (WEIGHTS_DIR).",
    "Modèle inconnu dans config.py (MODEL): {model}. Valeurs possibles: \"retinamil\" ou \"shared_retinamil\".":
        "Unknown model in config.py (MODEL): {model}. Possible values: \"retinamil\" or \"shared_retinamil\".",
    "Résultat provisoire, affinage en cours ({done}/{total} copies augmentées): les valeurs peuvent encore changer légèrement":
        "Provisional result, refining ({done}/{total} augmented copies): the values may still change slightly",
    "Analyse en cours: import impossible pour le moment.": "Analysis running: images cannot be imported for now.",
    #--------------------------------------------
    #--------------------------------------------
    # Thresholds dialog
    "Seuils": "Thresholds",
    "Régler les seuils utilisés pour les verdicts PRÉSENCE / ABSENCE. Valeurs par défaut: indice de Youden sur le jeu de validation.":
        "Set the thresholds used for the PRESENT / ABSENT verdicts. Defaults: Youden index on the validation set.",
    "Seuils mis à jour": "Thresholds updated",
    #--------------------------------------------
    #--------------------------------------------
    # Import (one examination at a time)
    "Importer un fond d'oeil": "Import a fundus image",
    "Importer un dossier OCT": "Import an OCT folder",
    "Images (*.jpg *.jpeg *.png *.gif *.bmp *.webp *.tif *.tiff);;Tous les fichiers (*)":
        "Images (*.jpg *.jpeg *.png *.gif *.bmp *.webp *.tif *.tiff);;All files (*)",
    "Type non pris en charge": "Unsupported type",
    "Sélectionnez une image de fond d'oeil.": "Select a fundus image.",
    "Dossier OCT invalide": "Invalid OCT folder",
    "Aucune image OCT exploitable n'a été trouvée dans ce dossier.": "No usable OCT image was found in this folder.",
    "Nouvel examen": "New examination",
    "Examen en cours": "Current examination",
    "Un examen est chargé ({name}). Ajouter cette image à cet examen (même oeil, même visite), ou commencer un nouvel examen ?":
        "An examination is loaded ({name}). Add this image to it (same eye, same visit), or start a new examination ?",
    "Ajouter à l'examen en cours": "Add to the current examination",
    "OCT du même examen": "OCT of the same examination",
    "Fond d'oeil du même examen": "Fundus image of the same examination",
    "Dossier OCT du même examen": "OCT folder of the same examination",
    "Un dossier OCT correspondant à ce fond d'oeil a été trouvé:\n{path}\n({n} coupes)":
        "An OCT folder matching this fundus image was found:\n{path}\n({n} B-scans)",
    "Aucun dossier OCT correspondant à ce fond d'oeil n'a été trouvé.\n(Recherché: un dossier \"{stem}\" à côté de l'image, ou dans un dossier OCT/ voisin.)":
        "No OCT folder matching this fundus image was found.\n(Looked for a \"{stem}\" folder next to the image, or in a neighbouring OCT/ folder.)",
    "Charger cet OCT": "Load this OCT",
    "Choisir un autre dossier…": "Choose another folder…",
    "Choisir le dossier OCT…": "Choose the OCT folder…",
    "Continuer sans OCT": "Continue without OCT",
    "Un fond d'oeil correspondant à ce dossier OCT a été trouvé:\n{path}":
        "A fundus image matching this OCT folder was found:\n{path}",
    "Aucun fond d'oeil correspondant à ce dossier OCT n'a été trouvé.\n(Recherché: une image \"{name}.*\" à côté du dossier, ou dans un dossier CFP/ voisin.)":
        "No fundus image matching this OCT folder was found.\n(Looked for a \"{name}.*\" image next to the folder, or in a neighbouring CFP/ folder.)",
    "Charger ce fond d'oeil": "Load this fundus image",
    "Choisir une autre image…": "Choose another image…",
    "Choisir le fond d'oeil…": "Choose the fundus image…",
    "Continuer sans fond d'oeil": "Continue without fundus image",
    "Examen chargé: {parts}": "Examination loaded: {parts}",
    "OCT {name} ({n} coupes)": "OCT {name} ({n} B-scans)",
    #--------------------------------------------
    #--------------------------------------------
    # Interface / drop zones
    "DONNÉES": "DATA",
    "Images à analyser": "Images to analyse",
    "Fond d'oeil": "Fundus",
    "OCT: B-scans": "OCT: B-scans",
    "◐  Carte d'attention": "◐  Attention map",
    "Afficher / masquer la contribution de chaque zone à la prédiction du signe sélectionné (bleu = en faveur de sa présence, jaune = en défaveur)":
        "Show / hide the contribution of each region to the prediction of the selected sign (blue = in favour of its presence, yellow = against)",
    "Déposez le dossier OCT ici\n(img_0.tiff, img_1.tiff, ...)": "Drop the OCT folder here\n(img_0.tiff, img_1.tiff, ...)",
    "Déposez le fond d'oeil ici\n(.jpg / .png / .tif)": "Drop the fundus image here\n(.jpg / .png / .tif)",
    "↺  Réinitialiser": "↺  Reset",
    "{folder}: {n} coupe(s), {m} analysée(s)": "{folder}: {n} B-scan(s), {m} analysed",
    " (coupes centrales dupliquées)": " (central B-scans duplicated)",
    "1 image chargée": "1 image loaded",
    #--------------------------------------------
    #--------------------------------------------
    # Results panel
    "LÉGENDE": "LEGEND",
    "Absence, confiance élevée: VPN ≥ 95 % (jeu de validation)": "Absent, high confidence: NPV ≥ 95 % (validation set)",
    "Absence, confiance modérée": "Absent, moderate confidence",
    "Incertain: à moins de {margin} du seuil": "Uncertain: within {margin} of the threshold",
    "Présence, confiance modérée": "Present, moderate confidence",
    "Présence, confiance élevée: VPP ≥ 95 % (jeu de validation)": "Present, high confidence: PPV ≥ 95 % (validation set)",
    "── ── Seuil de décision": "── ── Decision threshold",
    "▮  Probabilité prédite": "▮  Predicted probability",
    "Carte: zone en faveur du signe": "Map: region in favour of the sign",
    "Carte: zone en défaveur du signe": "Map: region against the sign",
    "Cliquer pour afficher la carte d'attention de ce signe sur les images":
        "Click to show the attention map of this sign on the images",
    "PRÉSENCE": "PRESENT",
    "ABSENCE": "ABSENT",
    "INCERTAIN": "UNCERTAIN",
    "RÉSULTATS": "RESULTS",
    "▶  LANCER L'ANALYSE": "▶  RUN ANALYSIS",
    "En attente des données…\n\nDéposez le fond d'oeil\net le dossier OCT,\npuis lancez l'analyse.":
        "Waiting for data…\n\nDrop the fundus image\nand the OCT folder,\nthen run the analysis.",
    #--------------------------------------------
    #--------------------------------------------
    # Probability bar
    "seuil": "thr.",
    "préd.": "pred.",
    #--------------------------------------------
    #--------------------------------------------
    # Detached viewer
    "Visionneuse": "Viewer",
    "Afficher / masquer la grille": "Show / hide the grid",
    "Aucune image": "No image",
    "Aucune image chargée à visualiser.": "No image loaded.",
    "⧉  Fenêtre détachée": "⧉  Separate window",
    "Ouvrir dans une fenêtre séparée (déplaçable sur un second écran)": "Open in a separate window (can be moved to a second screen)",
}


def _saved_language():
    lang = load_settings().get("language", DEFAULT_LANGUAGE)
    if lang in LANGUAGES:
        return lang
    else:
        return DEFAULT_LANGUAGE


_language = _saved_language()


def language():
    return _language


def set_language(lang):
    """Change the language (saved for the next launch). The interface must then be rebuilt."""
    global _language
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown language: {lang}")
    _language = lang
    settings = load_settings()
    settings["language"] = lang
    save_settings(settings)


def tr(text):
    """Translate a French interface string into the current language."""
    if _language == "en":
        return EN.get(text, text)
    else:
        return text


def missing_translations(root=None):
    """`tr("...")` literals of the source code without an English translation."""
    import ast
    from pathlib import Path

    root = Path(root or Path(__file__).resolve().parents[1])
    missing = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "tr" and node.args
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value not in EN):
                missing.append(f"{path.relative_to(root)}: {node.args[0].value!r}")
    return missing
