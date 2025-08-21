from typing import Dict
import mlflow
from flip_psro.helmets.Helmet import Helmet

class MetricsHelmet(Helmet):
    """Helmet that processes metrics artifacts.

    This helmet loads and processes the metrics data from a run's data directory.
    """

    def process(self) -> Dict[str, Dict[str, float]]:
        """Process metrics artifacts.

        Returns:
            Dictionary containing the processed metrics for each agent:
            {
                "defender": {"metric1": value1, ...},
                "attacker": {"metric1": value1, ...}
            }
        """
        if not self.run_id:
            raise ValueError("MetricsHelmet requires a specific run_id")

        metrics_path = mlflow.artifacts.download_artifacts(
            run_id=self.run_id, artifact_path="data/metrics.json"
        )
        if not metrics_path.exists():
            return {}

        return self._load_json(self.run_id, "data/metrics.json")
