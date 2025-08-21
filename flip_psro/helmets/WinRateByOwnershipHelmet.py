import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import mlflow

from flip_psro.helmets.Helmet import Helmet
from flip_psro.output_explorer import remove_episode_ndx


def format_for_latex(win_rate: float) -> str:
    return f"${win_rate * 100:.1f}$"


class WinRatesByOwnershipHelmet(Helmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        threshold_as_percentage: float = 50,
        output_format: str = "latex",
        cache=None,
    ):
        """Initialize the WinRatesByOwnershipHelmet.

        Args:
            experiment_id: MLflow experiment ID
            run_id: MLflow run ID
            percentage_threshold: Percentage threshold for win determination
            output_format: Format for output values. Options:
                - "latex": LaTeX formatted strings (default)
                - "raw": Raw numeric values (0-1 range for win rates)
                - "percentage": Raw percentage values (0-100 range)
            cache: Optional MLflowArtifactCache instance to use for downloads
        """
        super().__init__(experiment_id, run_id)
        self.threshold_as_percentage = threshold_as_percentage
        assert (
            self.threshold_as_percentage >= 0 and self.threshold_as_percentage <= 100
        ), "Percentage threshold must be between 0 and 100"
        self.output_format = output_format
        self.cache = cache

    def _get_ownership(self, resource_ndx: int) -> np.ndarray:
        """Load ownership matrix for a given resource."""
        path = f"data/resource_{resource_ndx}_owner.csv"

        if self.cache is not None:
            data_path = self.cache.get(run_id=self.run_id, artifact_path=path)
        else:
            data_path = mlflow.artifacts.download_artifacts(
                run_id=self.run_id, artifact_path=path
            )

        csv_data = pd.read_csv(data_path)
        # shape: (num_episodes, num_steps)
        data = remove_episode_ndx(csv_data).values
        return data

    def _get_agents(self) -> Dict[int, str]:
        """Load mapping of agent indices to names."""
        path = "agents.json"

        if self.cache is not None:
            agents_path = self.cache.get(run_id=self.run_id, artifact_path=path)
        else:
            agents_path = mlflow.artifacts.download_artifacts(
                run_id=self.run_id, artifact_path=path
            )

        with open(agents_path, "r") as f:
            data = json.load(f)
        return {int(k): v for k, v in data.items()}

    def _format_output(self, win_rate: float):
        """Format output based on the specified format."""
        if self.output_format == "latex":
            return format_for_latex(win_rate)
        elif self.output_format == "percentage":
            return (win_rate * 100).item()
        elif self.output_format == "raw":
            return win_rate.item()
        else:
            raise ValueError(f"Unknown output format: {self.output_format}")

    def process(self):
        agents_mapping = self._get_agents()
        defender_ndx = [k for k, v in agents_mapping.items() if v == "defender"][0]

        # Identify how many resource ownership files exist
        if self.cache is not None:
            data_dir = self.cache.get(run_id=self.run_id, artifact_path="data")
        else:
            data_dir = mlflow.artifacts.download_artifacts(
                run_id=self.run_id, artifact_path="data"
            )

        num_resources = len(
            [
                f
                for f in os.listdir(data_dir)
                if f.startswith("resource_") and f.endswith("_owner.csv")
            ]
        )

        # Determine the shape of the ownership data
        sample_data = self._get_ownership(0)
        num_episodes = sample_data.shape[0]
        ownership_matrix = np.zeros((num_resources, num_episodes))

        for resource_ndx in range(num_resources):
            ownership_data = self._get_ownership(
                resource_ndx
            )  # shape: (num_episodes, num_steps)
            defender_ownership = (ownership_data == defender_ndx).mean(
                axis=1
            ) * 100  # % per episode
            ownership_matrix[resource_ndx] = defender_ownership

        avg_ownership = ownership_matrix.mean(
            axis=0
        )  # average % across resources for each episode
        defender_wins = (avg_ownership > self.threshold_as_percentage).sum()
        attacker_wins = len(avg_ownership) - defender_wins

        defender_win_rate = defender_wins / len(avg_ownership)
        attacker_win_rate = attacker_wins / len(avg_ownership)

        results = {
            "win_rate": {
                "defender": self._format_output(defender_win_rate),
                "attacker": self._format_output(attacker_win_rate),
            }
        }
        return results


class DefenderWinRateByOwnershipHelmet(WinRatesByOwnershipHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        threshold_as_percentage: float = 50,
        output_format: str = "latex",
        cache=None,
    ):
        super().__init__(
            experiment_id, run_id, threshold_as_percentage, output_format, cache
        )

    def process(self):
        result = super().process()
        return result["win_rate"]["defender"]


class AttackerWinRateByOwnershipHelmet(WinRatesByOwnershipHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        threshold_as_percentage: float = 50,
        output_format: str = "latex",
        cache=None,
    ):
        super().__init__(
            experiment_id, run_id, threshold_as_percentage, output_format, cache
        )

    def process(self):
        result = super().process()
        return result["win_rate"]["attacker"]
