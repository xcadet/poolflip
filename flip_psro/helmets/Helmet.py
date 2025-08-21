import json
import socket
import tempfile
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np
import yaml
from mlflow.tracking import MlflowClient


class Helmet(ABC):
    """Base class for all helmets that process MLflow artifacts.

    A helmet is a processor that takes a MLflow experiment run's artifacts and computes
    specific values based on their content. Each helmet type implements its own logic
    for processing the artifacts.

    Args:
        experiment_id: The MLflow experiment ID to process
        run_id: Optional specific run ID to process. If not provided, will process all runs
               in the experiment.
    """

    def __init__(self, experiment_id: str, run_id: Optional[str] = None):
        self.client = MlflowClient()
        self.experiment_id = experiment_id
        self.run_id = run_id

    def _load_yaml(self, run_id: str, artifact_path: str) -> Dict[str, Any]:
        """Load a YAML artifact as a dictionary.

        Args:
            run_id: The MLflow run ID
            artifact_path: The path to the YAML artifact

        Returns:
            Dictionary containing the YAML contents
        """
        yaml_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_path
        )
        with open(yaml_path) as f:
            return yaml.safe_load(f)

    def _load_json(self, run_id: str, artifact_path: str) -> Dict[str, Any]:
        """Load a JSON artifact as a dictionary.

        Args:
            run_id: The MLflow run ID
            artifact_path: The path to the JSON artifact

        Returns:
            Dictionary containing the JSON contents
        """
        json_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_path
        )
        with open(json_path) as f:
            return json.load(f)

    def _log_metrics_from_value(
        self, value: Any, prefix: str = "", step: Optional[int] = None
    ) -> None:
        """Recursively log metrics from a value.

        Args:
            value: The value to extract metrics from
            prefix: Prefix for metric names
            step: Optional step number for the metric
        """
        if isinstance(value, (int, float)):
            metric_name = prefix.rstrip("_")
            mlflow.log_metric(metric_name, value, step=step)
        elif isinstance(value, (list, np.ndarray)):
            if len(value) > 0 and isinstance(value[0], (int, float)):
                # Log array statistics
                arr = np.array(value)
                mlflow.log_metric(f"{prefix}mean", float(arr.mean()), step=step)
                mlflow.log_metric(f"{prefix}std", float(arr.std()), step=step)
                mlflow.log_metric(f"{prefix}min", float(arr.min()), step=step)
                mlflow.log_metric(f"{prefix}max", float(arr.max()), step=step)
                # Log individual values if array is small
                if len(arr) <= 10:
                    for i, v in enumerate(arr):
                        mlflow.log_metric(f"{prefix}value_{i}", float(v), step=step)
        elif isinstance(value, dict):
            for key, subvalue in value.items():
                new_prefix = f"{prefix}{key}_" if prefix else f"{key}_"
                self._log_metrics_from_value(subvalue, new_prefix, step)

    def _get_agents(self) -> List[str]:
        """Get the agents from the experiment.

        Returns:
            List of agent names
        """
        return {
            int(agent_ndx): agent_name
            for agent_ndx, agent_name in self._load_json(
                self.run_id, "agents.json"
            ).items()
        }

    def execute(self) -> Any:
        """Execute the helmet processing and log results to MLflow.

        This method wraps the process() method with MLflow logging. It creates a new
        child run in the source experiment and logs:
        - The helmet type
        - The processing results
        - Any metrics extracted from the results

        Returns:
            The processed results from process()
        """
        if not self.run_id:
            raise ValueError("execute() requires a specific run_id")

        # Create run name
        helmet_type = self.__class__.__name__
        run_name = f"{helmet_type}_{socket.gethostname()}_{int(time.time())}"

        # Create a child run
        with mlflow.start_run(
            run_name=run_name, experiment_id=self.experiment_id, nested=True
        ):
            # Log source information
            mlflow.set_tags(
                {
                    "source_run_id": self.run_id,
                    "helmet_type": helmet_type,
                    "host": socket.gethostname(),
                }
            )

            # Process the artifacts
            start_time = time.time()
            results = self.process()
            processing_time = time.time() - start_time

            # Log processing time
            mlflow.log_metric("processing_time_seconds", processing_time)

            # Log results as artifact
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as f:
                json.dump(results, f, indent=2)
                f.flush()
                mlflow.log_artifact(f.name, "results.json")

            # Log metrics from results
            self._log_metrics_from_value(results)

            return results

    @abstractmethod
    def process(self) -> Any:
        """Process the artifacts and return the computed value.

        This method must be implemented by each helmet type to define its specific
        processing logic.

        Returns:
            The computed value from processing the artifacts
        """
        pass
