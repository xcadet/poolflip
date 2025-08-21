import socket
import sys
import time
import traceback
from typing import Dict, Union, List

import mlflow
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf


def extract_run_ids(comma_separated_run_ids: str) -> List[str | None]:
    separated_run_ids = [
        run_id.strip() for run_id in comma_separated_run_ids.split(",")
    ]
    none_replaced = []
    for run_id in separated_run_ids:
        if run_id.lower() == "none":
            none_replaced.append(None)
        else:
            none_replaced.append(run_id)
    return none_replaced


class MLflowRunContext:
    """Context manager for MLflow runs with error handling.

    This context manager handles:
    1. Setting up MLflow tracking
    2. Creating and managing runs
    3. Error logging and run status updates
    4. Tag management
    """

    def __init__(
        self,
        project: str,
        step: str,
        agent_names: Dict[str, str],
        env_name: str,
        source: str = "eval.py",
    ):
        """Initialize the MLflow run context.

        Args:
            project: MLflow project name
            step: Pipeline step name
            agent_names: Dictionary mapping agent roles to names
            env_name: Name of environment configuration
            source: Source script name
        """
        self.project = project
        self.step = step
        self.agent_names = agent_names
        self.env_name = env_name
        self.source = source
        self.run = None
        self.run_id = None

    def __enter__(self):
        """Set up MLflow tracking and create a new run."""
        # Setup MLflow
        import os

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        mlflow.set_tracking_uri(tracking_uri)
        self._check_mlflow_connection()
        mlflow.set_experiment(self.project)

        experiment = mlflow.get_experiment_by_name(self.project)
        print(
            f"[MLflow] Using experiment '{experiment.name}' (ID: {experiment.experiment_id})"
        )

        # Create run name from agent names
        agent_str = "_".join(self.agent_names.values())
        run_name = f"{self.step}_{agent_str}_{socket.gethostname()}_{int(time.time())}"

        # Start run
        self.run = mlflow.start_run(run_name=run_name)
        self.run_id = self.run.info.run_id

        # Set basic tags
        mlflow.set_tags(
            {
                "pipeline_step": self.step,
                "env": self.env_name,
                "source": self.source,
                "host": socket.gethostname(),
                **{role: name for role, name in self.agent_names.items()},
            }
        )

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Handle run completion or errors."""
        if exc_type is not None:
            # Log error information
            error_msg = traceback.format_exc()
            mlflow.log_param("error_type", exc_type.__name__)
            mlflow.log_param("error_message", str(exc_val))
            mlflow.log_text(error_msg, "error_log.txt")

            # Mark run as failed
            client = MlflowClient()
            client.set_terminated(self.run_id, status="FAILED")
            mlflow.end_run(status="FAILED")

            # Print error to stderr
            print(
                f"[ERROR] Run failed for run ID {self.run_id}:\n{error_msg}",
                file=sys.stderr,
            )
            return False  # Re-raise the exception
        mlflow.end_run(status="FINISHED")
        return True

    def _check_mlflow_connection(self):
        """Check if MLflow tracking server is accessible."""
        try:
            client = MlflowClient()
            _ = client.search_experiments()
        except Exception as e:
            raise RuntimeError(f"Failed to connect to MLflow tracking server: {e}")

    def log_configs(self, base_cfg: DictConfig, agent_configs: Dict[str, DictConfig]):
        """Log configurations to MLflow.

        Args:
            base_cfg: Base configuration
            agent_configs: Dictionary mapping agent roles to configurations
        """
        # Log base config
        mlflow.log_params(OmegaConf.to_container(base_cfg, resolve=True))

        # Log agent configs
        for role, cfg in agent_configs.items():
            mlflow.log_params(
                {
                    f"{role}_{k}": v
                    for k, v in OmegaConf.to_container(cfg, resolve=True).items()
                }
            )

    def set_model_paths(
        self, run_ids: Dict[str, Union[str, List[str]]]
    ) -> Dict[str, Union[str, List[str]]]:
        """
        Set local model file paths from MLflow run IDs.

        Args:
            run_ids: Dict mapping agent roles to MLflow run IDs or list of run IDs.
                    For multiple attackers, provide a list of run IDs.

        Returns:
            Dict mapping agent roles to local model paths or list of local paths.
        """
        checkpoint_name = "checkpoints/defender_final_policy.pth"
        model_paths = {}

        for role, run_id in run_ids.items():
            if run_id is None:
                model_paths[role] = None
                continue

            if isinstance(run_id, list):
                paths = []
                for rid in run_id:
                    if rid is None:
                        paths.append(None)
                    else:
                        local_path = mlflow.artifacts.download_artifacts(
                            run_id=rid, artifact_path=checkpoint_name
                        )
                        paths.append(local_path)
                model_paths[role] = paths
            else:
                local_path = mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=checkpoint_name
                )
                model_paths[role] = local_path

        return model_paths
