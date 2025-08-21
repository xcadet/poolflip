from typing import Dict
from pathlib import Path
import mlflow
from flip_psro.helmets.Helmet import Helmet


class CheckpointHelmet(Helmet):
    """Helmet that processes model checkpoint artifacts.

    This helmet loads and processes the model checkpoint files from a run's
    checkpoints directory.
    """

    def process(self) -> Dict[str, Path]:
        """Process checkpoint artifacts.

        Returns:
            Dictionary mapping agent names to their checkpoint file paths:
            {
                "defender": Path(...),
                "attacker": Path(...)
            }
        """
        if not self.run_id:
            raise ValueError("CheckpointHelmet requires a specific run_id")

        checkpoints = {}
        for agent in ["defender", "attacker"]:
            checkpoint_path = mlflow.artifacts.download_artifacts(
                run_id=self.run_id,
                artifact_path=f"checkpoints/{agent}_final_policy.pth",
            )
            if checkpoint_path.exists():
                checkpoints[agent] = checkpoint_path

        return checkpoints
