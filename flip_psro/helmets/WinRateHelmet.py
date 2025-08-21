import json
from typing import Optional

import numpy as np
import pandas as pd
import mlflow

from flip_psro.helmets.Helmet import Helmet
from flip_psro.output_explorer import remove_episode_ndx


def format_for_latex(win_rate: float) -> str:
    return f"${win_rate * 100:.1f}$"


class WinRatesByRewardHelmet(Helmet):
    """
    In the two player case, we only need to have one value each.
    But in the multiplayer case, we need to have some kind of matrix ???
    |         | player1 | player2 | player3 |
    |---------|---------|---------|---------|
    | player1 | 0.5     | 0.3     | 0.2     |
    | player2 | 0.4     | 0.6     | 0.1     |
    | player3 | 0.3     | 0.2     | 0.7     |
    """

    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        """Initialize the WinRatesByRewardHelmet.

        Args:
            experiment_id: MLflow experiment ID
            run_id: MLflow run ID
            output_format: Format for output values. Options:
                - "latex": LaTeX formatted strings (default)
                - "raw": Raw numeric values (0-1 range for win rates)
                - "percentage": Raw percentage values (0-100 range)
        """
        super().__init__(experiment_id, run_id)
        self.output_format = output_format

    def _get_reward(self, agent: str):
        path = f"data/player_{agent}_rewards.csv"
        data_path = mlflow.artifacts.download_artifacts(
            run_id=self.run_id, artifact_path=path
        )
        csv_data = pd.read_csv(data_path)
        data = remove_episode_ndx(csv_data).values
        return data

    def _get_agents(self):
        data_path = mlflow.artifacts.download_artifacts(
            run_id=self.run_id, artifact_path="agents.json"
        )
        with open(data_path, "r") as f:
            data = json.load(f)
        return {int(k): v for k, v in data.items()}

    def _format_output(self, win_rate: float):
        assert isinstance(win_rate, float), "Win rate must be a float"
        assert win_rate >= 0 and win_rate <= 1, "Win rate must be between 0 and 1"
        """Format output based on the specified format."""
        if self.output_format == "latex":
            return format_for_latex(win_rate)
        elif self.output_format == "percentage":
            return win_rate * 100
        elif self.output_format == "raw":
            return win_rate
        else:
            raise ValueError(f"Unknown output format: {self.output_format}")

    def process(self):
        agents_mapping = self._get_agents()
        num_agents = len(agents_mapping)
        num_games = self._get_reward(list(agents_mapping.values())[0]).shape[0]
        rewards_matrix = np.zeros((num_games, num_agents))
        win_loss_matrix = np.zeros((num_games, num_agents), dtype=bool)

        assert num_agents == 2, "We only support two players for now"
        for agent_ndx, agent_name in agents_mapping.items():
            rewards = self._get_reward(agent_name)
            summed_per_episode = rewards.sum(axis=1)
            rewards_matrix[:, agent_ndx] = summed_per_episode
        # The winner is the one with the max reward
        winners = np.argmax(rewards_matrix, axis=1)
        # So the win_loss_matrix is 1 if the agent is the winner, 0 otherwise
        win_loss_matrix[np.arange(num_games), winners] = 1
        # And the win rate is the mean of the win_loss_matrix
        win_rate = win_loss_matrix.mean(axis=0)
        results = {
            "win_rate": {
                agent_name: self._format_output(win_rate[agent_ndx])
                for agent_ndx, agent_name in agents_mapping.items()
            }
        }
        return results


class DefenderWinRateByRewardHelmet(WinRatesByRewardHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        super().__init__(experiment_id, run_id, output_format)

    def process(self):
        result = super().process()
        return result["win_rate"]["defender"]


class AttackerWinRateByRewardHelmet(WinRatesByRewardHelmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_format: str = "latex",
    ):
        super().__init__(experiment_id, run_id, output_format)

    def process(self):
        result = super().process()
        return result["win_rate"]["attacker"]
