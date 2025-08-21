import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from flip_psro.visualization.GameTrackerVisualization import remove_episode_ndx


class ExperimentHead:
    def __init__(self, root: Path):
        self.root = root

    def get_agent_to_ndx(self) -> Dict[str, int]:
        with open(self.root / "agents.json", "r") as f:
            agents = json.load(f)
        return {agent: int(ndx) for ndx, agent in agents.items()}

    def extract_agent_reward(self, agent: str) -> np.ndarray:
        csv_data = pd.read_csv(self.root / f"player_{agent}_rewards.csv")
        data = remove_episode_ndx(csv_data).values
        summed_per_episode = data.sum(axis=1)
        return summed_per_episode

    def has_final_policy(self, agent: str) -> bool:
        return self.get_final_policy_path(agent).exists()

    def get_final_policy_path(self, agent: str) -> Path:
        return self.root / f"{agent}_final_policy.pth"

    def get_agents_representation(self) -> List[str]:
        with open(self.root / "agents_repr.json", "r") as f:
            return json.load(f)

    def get_checkpoint_path(self, agent: str, iteration: int) -> Path:
        return self.root / f"{agent}_{iteration}_policy.pth"

    def has_checkpoint(self, agent: str, iteration: int) -> bool:
        return self.get_checkpoint_path(agent, iteration).exists()

    def get_resource_ownership(self, resource_ndx: int) -> np.ndarray:
        csv_data = pd.read_csv(self.root / f"resource_{resource_ndx}_owner.csv")
        data = remove_episode_ndx(csv_data).values
        return data

    def __repr__(self):
        return f"ExperimentHead(root={self.root})"


def format_for_table(array: np.ndarray) -> str:
    mean = array.mean()
    std = array.std()
    return f"${mean:.1f}_" + "{(" + f"\\pm {std:.1f}" + ")}$"


class BlueOwnershipHelmet:
    def __init__(self, head: ExperimentHead):
        self.head = head
        self.defender_ndx = head.get_agent_to_ndx()["defender"]

    def get_resource_ownership(self, resource_ndx: int) -> np.ndarray:
        return self.head.get_resource_ownership(resource_ndx)

    def get_defender_ownership(self, resource_ndx: int) -> np.ndarray:
        return (
            (self.get_resource_ownership(resource_ndx) == self.defender_ndx).sum(axis=1)
            / self.game_length
            * 100
        )

    @property
    def game_length(self) -> int:
        return self.head.get_resource_ownership(0).shape[1]
