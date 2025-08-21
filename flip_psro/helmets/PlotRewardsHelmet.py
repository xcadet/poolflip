import os
from typing import Optional

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from flip_psro.helmets.Helmet import Helmet
from flip_psro.output_explorer import remove_episode_ndx


class PlotRewardsHelmet(Helmet):
    def __init__(
        self,
        experiment_id: str,
        run_id: Optional[str] = None,
        output_dir: Optional[str] = None,
        save_format: str = "png",
    ):
        super().__init__(experiment_id, run_id)
        self.output_dir = output_dir
        self.save_format = save_format

    def get_reward(self, agent: str):
        data_path = mlflow.artifacts.download_artifacts(
            run_id=self.run_id, artifact_path=f"data/player_{agent}_rewards.csv"
        )
        csv_data = pd.read_csv(data_path)
        data = remove_episode_ndx(csv_data).values
        summed_per_episode = data.sum(axis=1)
        return summed_per_episode

    def process(self):
        defender_rewards = self.get_reward("defender")
        attacker_rewards = self.get_reward("attacker")
        episodes = list(range(len(defender_rewards)))
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.plot(episodes, defender_rewards, label="Defender")
        ax.plot(episodes, attacker_rewards, label="Attacker")
        ax.legend()
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.set_title("Rewards over episodes")

        # Save the plot as an MLflow artifact
        mlflow.log_figure(fig, f"rewards_plot.{self.save_format}")
        if self.output_dir:
            plt.savefig(
                os.path.join(self.output_dir, f"rewards_plot.{self.save_format}")
            )
            plt.close(fig)
        plt.close(fig)  # Close the figure to free memory

        return {"rewards_plot": "rewards_plot.png"}
