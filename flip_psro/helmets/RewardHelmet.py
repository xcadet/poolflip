from typing import Optional

import pandas as pd
import mlflow

from flip_psro.helmets.Helmet import Helmet
from flip_psro.output_explorer import remove_episode_ndx


def format_for_latex(mean: float, std: float) -> str:
    return f"${mean:.1f}_" + f"{{\\pm {std:.1f}" + "}$"


class RewardsHelmet(Helmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        """Initialize the RewardsHelmet.

        Args:
            experiment_id: MLflow experiment ID
            run_id: MLflow run ID
            output_format: Format for output values. Options:
                - "latex": LaTeX formatted strings (default)
                - "mean": Raw mean values only
                - "std": Raw std values only
                - "both": Dictionary with separate mean and std
                - "raw": Full statistics dictionary
        """
        super().__init__(experiment_id, run_id)
        self.output_format = output_format

    def get_reward(self, agent: str):
        data_path = mlflow.artifacts.download_artifacts(
            run_id=self.run_id, artifact_path=f"data/player_{agent}_rewards.csv"
        )
        csv_data = pd.read_csv(data_path)
        data = remove_episode_ndx(csv_data).values
        summed_per_episode = data.sum(axis=1)
        return summed_per_episode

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
            rewards = self.get_reward(agent_name)
            stats = {
                "mean": rewards.mean(),
                "std": rewards.std(),
                "min": rewards.min(),
                "max": rewards.max(),
            }
            results[agent_name] = self._format_output(stats)
        return results


class RewardsHelmetForTable(RewardsHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        super().__init__(experiment_id, run_id, output_format)

    def process(self):
        # Override the parent to maintain backward compatibility
        if self.output_format == "latex":
            agents = self._get_agents()
            # print(agents)
            new_results = {}
            for _, agent_name in agents.items():
                rewards = self.get_reward(agent_name)
                mean, std = rewards.mean(), rewards.std()
                new_results[agent_name] = format_for_latex(mean, std)
            return new_results
        else:
            return super().process()


class DefenderRewardTableHelmet(RewardsHelmetForTable):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        super().__init__(experiment_id, run_id, output_format)

    def process(self):
        results = super().process()
        return results["defender"]


class AttackerRewardTableHelmet(RewardsHelmetForTable):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        super().__init__(experiment_id, run_id, output_format)

    def process(self):
        results = super().process()
        return results["attacker"]
