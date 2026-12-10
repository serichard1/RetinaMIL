import json
from pathlib import Path

from PySide6.QtCore import QStandardPaths

import config


def _config_path():
    """Retourne le chemin du fichier de configuration JSON (créé dans le dossier de config de l'OS)."""
    cfg_dir = Path(
        QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)
    )
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / "oeil_analyzer_settings.json"


def load_settings():
    """Charge les paramètres partagés de l'application."""

    cfg = _config_path()
    if not cfg.exists():
        return {}
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        else:
            return {}
    except Exception:
        return {}


def save_settings(settings):
    """Enregistre les paramètres partagés de l'application."""

    cfg = _config_path()
    try:
        cfg.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _thresholds_key():
    if config.MODEL == "retinamil":
        return "thresholds"
    return f"thresholds_{config.MODEL}"


def load_saved_thresholds():
    """Charge les seuils personnalisés sauvegardés, s'il y en a."""

    settings = load_settings()
    raw = settings.get(_thresholds_key())
    if not isinstance(raw, dict):
        return None
    thresholds = {}
    for key, value in raw.items():
        try:
            thresholds[str(key)] = float(value)
        except Exception:
            continue
    return thresholds or None


def save_thresholds(thresholds):
    """Enregistre les seuils personnalisés pour le prochain lancement."""

    settings = load_settings()
    settings[_thresholds_key()] = {str(key): float(value) for key, value in thresholds.items()}
    save_settings(settings)


def clear_saved_thresholds():
    """Supprime les seuils personnalisés pour revenir aux valeurs CSV."""

    settings = load_settings()
    settings.pop(_thresholds_key(), None)
    save_settings(settings)