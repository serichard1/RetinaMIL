from pathlib import Path


class AppState:
    """Modèle central de l'état métier, indépendant des widgets Qt."""

    def __init__(self):
        self.project_dir = None  # dossier du projet: les résultats y sont enregistrés après chaque analyse
        self.last_results_csv_path = None
        self.last_results_rows = []
        self.last_attention = {}
        self.undo_fundus_reset_stack = []

    def clear_results(self):
        self.last_results_csv_path = None
        self.last_results_rows = []
        self.last_attention = {}

    def clear_all(self):
        self.clear_results()
        self.undo_fundus_reset_stack = []

    @property
    def has_results(self):
        """Indique si au moins une ligne de résultat est en mémoire."""
        return bool(self.last_results_rows)

    @property
    def has_saved_results(self):
        """Indique si le CSV de résultats existe réellement sur le disque."""
        return bool(
            self.last_results_csv_path and Path(self.last_results_csv_path).exists()
        )
