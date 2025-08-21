from typing import Optional

import numpy as np
import pandas as pd
import mlflow
import json
import os

from flip_psro.helmets.Helmet import Helmet
from flip_psro.output_explorer import remove_episode_ndx


def format_for_latex(mean: float, std: float) -> str:
    return f"${mean:.1f}_" + f"{{\\pm {std:.1f}" + "}$"


class OwnershipHelmet(Helmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
        cache=None,
    ):
        """Initialize the OwnershipHelmet.

        Args:
            experiment_id: MLflow experiment ID
            run_id: MLflow run ID
            output_format: Format for output values. Options:
                - "latex": LaTeX formatted strings (default)
                - "mean": Raw mean values only
                - "std": Raw std values only
                - "both": Dictionary with separate mean and std
                - "raw": Full statistics dictionary
            cache: Optional MLflowArtifactCache instance to use for downloads
        """
        super().__init__(experiment_id, run_id)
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

    def _get_agents(self) -> dict:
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

    def get_ownership_percentage(self, agent: str) -> np.ndarray:
        """Get ownership percentage per episode for a given agent."""
        agents_mapping = self._get_agents()
        agent_ndx = [k for k, v in agents_mapping.items() if v == agent][0]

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
            agent_ownership = (ownership_data == agent_ndx).mean(
                axis=1
            ) * 100  # % per episode
            ownership_matrix[resource_ndx] = agent_ownership

        avg_ownership = ownership_matrix.mean(
            axis=0
        )  # average % across resources for each episode
        return avg_ownership

    def _format_output(self, stats: dict):
        """Format output based on the specified format."""
        if self.output_format == "latex":
            return format_for_latex(stats["mean"], stats["std"])
        elif self.output_format == "mean":
            return stats["mean"]
        elif self.output_format == "std":
            return stats["std"]
        elif self.output_format == "both":
            return {"mean": stats["mean"], "std": stats["std"]}
        elif self.output_format == "raw":
            return stats
        else:
            raise ValueError(f"Unknown output format: {self.output_format}")

    def process(self):
        agents = self._get_agents()
        # print(agents)
        results = {}
        for _, agent_name in agents.items():
            ownership_percentages = self.get_ownership_percentage(agent_name)
            stats = {
                "mean": ownership_percentages.mean(),
                "std": ownership_percentages.std(),
                "min": ownership_percentages.min(),
                "max": ownership_percentages.max(),
            }
            results[agent_name] = self._format_output(stats)
        return results


class OwnershipHelmetForTable(OwnershipHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
        cache=None,
    ):
        super().__init__(experiment_id, run_id, output_format, cache)

    def process(self):
        # Override the parent to maintain backward compatibility
        if self.output_format == "latex":
            agents = self._get_agents()
            # print(agents)
            new_results = {}
            for _, agent_name in agents.items():
                ownership_percentages = self.get_ownership_percentage(agent_name)
                mean, std = ownership_percentages.mean(), ownership_percentages.std()
                new_results[agent_name] = format_for_latex(mean, std)
            return new_results
        else:
            return super().process()


class DefenderOwnershipTableHelmet(OwnershipHelmetForTable):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
        cache=None,
    ):
        super().__init__(experiment_id, run_id, output_format, cache)

    def process(self):
        results = super().process()
        return results["defender"]


class AttackerOwnershipTableHelmet(OwnershipHelmetForTable):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
        cache=None,
    ):
        super().__init__(experiment_id, run_id, output_format, cache)

    def process(self):
        results = super().process()
        return results["attacker"]
