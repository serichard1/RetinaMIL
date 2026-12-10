import logging
import math
import tempfile
from pathlib import Path

import config

from .i18n import tr
from .result_catalog import DISEASES, THRESHOLDS, prediction_code, write_results_csv

logger = logging.getLogger(__name__)

## définitions du style des cartes de contribution
# on utilise les couleurs bleues pour contribution positive,
# et jaune pour négatives, et on choisit grisâtre lorsque prédictions
# très proches du seuil...
_HEATMAP_ALPHA = 0.8
_BLUE_STOPS = (
    (0.0, (247, 251, 255)),
    (0.35, (222, 235, 247)),
    (0.6, (158, 202, 225)),
    (1.0, (8, 48, 107)),
)
_ATTENTION_BLUE_STOPS = (
    (0.0, (255, 255, 255)),
    (1.0, (21, 101, 192)),
)
_ATTENTION_YELLOW_STOPS = (
    (0.0, (255, 255, 255)),
    (1.0, (255, 215, 0)),
)

def _clamp(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, value))


def _lerp_channel(start, end, ratio):
    return int(round(start + (end - start) * ratio))


def _blend_rgb(start, end, ratio):
    return tuple(_lerp_channel(s, e, ratio) for s, e in zip(start, end))


def _blues_rgba(value, alpha=_HEATMAP_ALPHA, stops=_BLUE_STOPS):
    normalized = _clamp(float(value))
    for stop_index, (stop_value, stop_color) in enumerate(stops):
        if normalized <= stop_value:
            if stop_index == 0:
                rgb = stop_color
            else:
                prev_value, prev_color = stops[stop_index - 1]
                if stop_value <= prev_value:
                    ratio = 0.0
                else:
                    ratio = (normalized - prev_value) / (stop_value - prev_value)
                rgb = _blend_rgb(prev_color, stop_color, ratio)
            break
    else:
        rgb = stops[-1][1]

    return (*rgb, int(round(_clamp(alpha) * 255)))


def attention_colors(attention, threshold):
    """ Chaque patch de la grille a une contribution positive/negative, qui correspond à un logit pour le patch (le
    logit "final" à l'échelle de l'image est la somme des contributions de chacun des patch): voir retinamil/predictor.py. 
    
    On centre l'affichage des couleurs sur les seuils de décision: c'est IMPORTANT parce qu'avec un seuil de 0.25, si tous les patches sont à 0.3, ils seront jaunes même si la prédiction est > 0.25 et donc positive
     
    On retire donc à chaque patch sa part du seuil, (logit(seuil) + offset) x poids.
    """
    t = min(max(float(threshold), 1e-4), 1.0 - 1e-4)
    level = math.log(t / (1.0 - t)) + attention["offset"]
    fundus = {cell: value - level * weight for cell, (value, weight) in attention["fundus"].items()}
    oct_slices = {
        index: {cell: value - level * weight for cell, (value, weight) in cells.items()}
        for index, cells in attention["oct"].items()
    }
    all_values = list(fundus.values()) + [v for cells in oct_slices.values() for v in cells.values()]
    vmax = max((abs(v) for v in all_values), default=0.0) or 1.0

    def color(value):
        intensity = abs(value) / vmax
        if value >= 0:
            stops = _ATTENTION_BLUE_STOPS
        else:
            stops = _ATTENTION_YELLOW_STOPS
        return _blues_rgba(intensity, alpha=_HEATMAP_ALPHA * intensity, stops=stops)

    return (
        {cell: color(v) for cell, v in fundus.items()},
        {index: {cell: color(v) for cell, v in cells.items()} for index, cells in oct_slices.items()},
    )


def _attention_cells(maps, oct_images):
    import numpy as np
    from retinamil.preprocessing import oct_slice_sources

    if oct_images:
        sources = oct_slice_sources(oct_images)
    else:
        sources = []
    def grid_cells(v, w):
        return {(int(r), int(c)): (float(v[r, c]), float(w[r, c])) for r, c in zip(*np.nonzero(w > 0))}

    cells = {}
    for disease, data in maps.items():
        if isinstance(data["values"], list):
            grids = list(zip(data["values"], 
                             data["weights"]))
        else:
            grids = [(data["values"], data["weights"])]

        item = {"fundus": {}, 
                "oct": {}, 
                "offset": float(data.get("offset", 0.0))}
        
        for values, weights in grids:
            values = np.asarray(values, dtype=float)
            weights = np.asarray(weights, dtype=float)
            if values.ndim == 2:
                item["fundus"] = grid_cells(values, weights)
            else:
                for s, path in enumerate(sources):
                    index = oct_images.index(path)
                    if index not in item["oct"]:  # coupe répétée (volume de moins de 18 coupes)
                        item["oct"][index] = grid_cells(values[s // 3], weights[s // 3])
        cells[disease] = item
    return cells


def load_retinamil():
    from retinamil import RetinaMIL, SharedRetinaMIL

    if not Path(config.WEIGHTS_DIR).is_dir():
        raise FileNotFoundError(
            tr("Poids RetinaMIL introuvables: {path}. Indiquez le dossier dans config.py (WEIGHTS_DIR).").format(
                path=config.WEIGHTS_DIR
            )
        )
    logger.info("Chargement de %s depuis %s", config.MODEL, config.WEIGHTS_DIR)
    if config.MODEL == "shared_retinamil":
        return SharedRetinaMIL()
    elif config.MODEL == "retinamil":
        return RetinaMIL()
    else:
        raise ValueError(
            tr("Modèle inconnu dans config.py (MODEL): {model}. Valeurs possibles: \"retinamil\" ou \"shared_retinamil\".").format(
                model=config.MODEL
            )
        )


class AnalysisResult:
    def __init__(self, row, csv_path, attention=None, progress=(0, 0)):
        self.row = row
        self.csv_path = csv_path
        if attention is None:
            attention = {}
        self.attention = attention
        self.progress = progress  # on fait test-time augmentation: copies augmentées traitées / total


class AnalysisService:
    """Appel du modèle RetinaMIL.

    - input de `model_runner`:
            - `eye_id` (issu du filename)
            - `image_id` (issu du filename)
            - `modality`(`CFP`, `OCT` ou `CFP/OCT`).
      - `dataset` (si présent dans le filename)
      - `patient_id` (si présent dans le filename)
      - `fundus_path`: chemin du fond d'oeil, ou `None`.
      - `oct_images`: liste des coupes OCT chargées.

    - Output du `model_runner`:
      - `probabilities`: dictionnaire `{label: score}`.
      - `attention`: pour chaque signe clinique, `{"values": grille, "weights": grille, "offset": float}`:
        contribution de chaque patch (grille 12 × 12 pour le fond d'oeil, (6, 4, 4) pour l'OCT), voir retinamil/predictor.py ;
      - `progress` (optionnel), si utilisation de test-time augmentation, tuple: (copies traitées, total)

    - Par défaut (`model_runner=None`), le modèle est RetinaMIL (`load_retinamil`), chargé au
      premier appel.
    """

    def __init__(self, work_dir=None, model_runner=None):
        if work_dir:
            self.work_dir = Path(work_dir)
        else:
            self.work_dir = Path(tempfile.gettempdir()) / "amd_analyzer"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.model_runner = model_runner
        logger.debug("AnalysisService using work_dir=%s", self.work_dir)

    def run(
        self,
        *,
        image_id,
        fundus_path=None,
        oct_images=None,
        modality="UNKNOWN",
        dataset="LOCAL",
        patient_id="unknown",
        on_progress=None,
    ):
        oct_images = list(oct_images or [])
        if not fundus_path and not oct_images:
            raise ValueError("At least one modality is required")

        if self.model_runner is None:
            self.model_runner = load_retinamil()

        model_inputs = {
            "eye_id": image_id,
            "image_id": image_id,
            "modality": modality,
            "dataset": dataset,
            "patient_id": patient_id,
            "fundus_path": fundus_path,
            "oct_images": list(oct_images),
        }
        if on_progress is not None:
            model_inputs["on_progress"] = lambda output: on_progress(
                self._to_result(output, model_inputs, csv_path=None)
            )

        model_output = self.model_runner(model_inputs)
        result = self._to_result(model_output, model_inputs, csv_path=None)
        result.csv_path = write_results_csv(self.work_dir / "results.csv", result.row)
        logger.info("Analysis complete; results written to %s", result.csv_path)
        return result

    def _to_result(self, model_output, model_inputs, csv_path):

        image_id = model_inputs["image_id"]
        modality = model_inputs["modality"]
        dataset = model_inputs["dataset"]
        patient_id = model_inputs["patient_id"]
        oct_images = model_inputs["oct_images"]
        if not isinstance(model_output, dict):
            raise TypeError("Le modèle doit renvoyer un dictionnaire.")

        probabilities = model_output.get("probabilities")
        if not isinstance(probabilities, dict):
            raise ValueError("Le modèle doit renvoyer une clé 'probabilities'.")

        resolved_id = str(model_output.get("eye_id", model_output.get("image_id", image_id)))
        row = {
            "image_id": resolved_id,
            "eye_id": resolved_id,
            "modality": str(model_output.get("modality", modality)),
            "dataset": str(model_output.get("dataset", dataset)),
            "patient_id": str(model_output.get("patient_id", patient_id)),
        }
        for disease in DISEASES:
            if disease not in probabilities:
                continue
            prob = max(0.0, min(1.0, float(probabilities[disease])))
            row[f"prob_{disease}"] = prob
            row[f"pred_{disease}"] = prediction_code(prob, THRESHOLDS[disease])

        attention = _attention_cells(model_output.get("attention", {}), list(oct_images))
        progress = tuple(model_output.get("progress", (0, 0)))
        return AnalysisResult(row=row, csv_path=csv_path, attention=attention, progress=progress)
