from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import omegaconf
import pandas as pd

from poolflip.utils import (
    ACTION_FLIP,
    ACTION_SLEEP,
    get_resource_action_from_action_ndx,
    get_resource_from_action_ndx,
)
from poolflip.plot_utils import ACTION_TO_COLORS

DEFENDER_COLOR = (0.0, 0.0, 1.0, 0.5)
ATTACKER_COLOR = (1.0, 0.0, 0.0, 0.5)

DEFENDER_FLIP_COLOR = (0.0, 0.0, 1.0, 1.0)
ATTACKER_FLIP_COLOR = (1.0, 0.0, 0.0, 1.0)
BOTH_FLIP_COLOR = (1.0, 1.0, 0.0, 1.0)


def get_action_based_on_resource_and_action_ndx(
    actions, resource_ndx, num_resources, num_actions_per_resource
):
    values = np.full_like(actions, ACTION_SLEEP)
    for i in range(actions.shape[0]):
        for j in range(actions.shape[1]):
            resource_of_action, action_of_resource = (
                get_resource_from_action_ndx(
                    actions[i, j], num_resources, num_actions_per_resource
                ),
                get_resource_action_from_action_ndx(
                    actions[i, j], num_resources, num_actions_per_resource
                ),
            )
            if resource_of_action == resource_ndx:
                values[i, j] = action_of_resource
    return values


def plot_actions(actions, resource_ndx, num_actions_per_resource, name="", ax=None):
    to_display = np.ones((actions.shape[0], actions.shape[1], 4))
    grid_size = actions.shape[0]
    ax.set_xticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    ax.set_yticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)

    # Create array for imshow
    for action, color in ACTION_TO_COLORS.items():
        to_display[actions == action, :] = color

    # Create the main plot
    ax.imshow(to_display)
    ax.set_title(name)
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Episode")


def plot_resource_status(
    defender_actions, attacker_actions, resource_owner, resource_ndx, ax=None
):
    # print(defender_actions, attacker_actions, resource_owner)
    grid_size = defender_actions.shape[0]
    assert (
        defender_actions.shape[1] == grid_size
    ), f"Defender actions shape: {defender_actions.shape}, grid size: {grid_size}"
    canvas = np.zeros((grid_size, grid_size, 4))
    defender_ndx = 1
    attacker_ndx = 0
    canvas[resource_owner == defender_ndx, :] = DEFENDER_COLOR
    canvas[resource_owner == attacker_ndx, :] = ATTACKER_COLOR
    DEFENDER_FLIPS = defender_actions == ACTION_FLIP
    ATTACKER_FLIPS = attacker_actions == ACTION_FLIP
    BOTH_FLIPS = DEFENDER_FLIPS & ATTACKER_FLIPS
    ONLY_DEFENDER_FLIPS = DEFENDER_FLIPS & ~ATTACKER_FLIPS
    ONLY_ATTACKER_FLIPS = ~DEFENDER_FLIPS & ATTACKER_FLIPS
    canvas[ONLY_DEFENDER_FLIPS, :] = DEFENDER_FLIP_COLOR
    canvas[ONLY_ATTACKER_FLIPS, :] = ATTACKER_FLIP_COLOR
    canvas[BOTH_FLIPS, :] = BOTH_FLIP_COLOR
    ax.imshow(canvas)
    ax.set_xticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    ax.set_yticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    ax.set_title(f"Resource {resource_ndx} status")
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Episode")


def remove_episode_ndx(df):
    return df.drop(columns=["episode_ndx"])


def plot_rewards(rewards, name, ax=None):
    rewards = rewards.values
    assert rewards.ndim == 2, f"Rewards shape: {rewards.shape}"
    assert rewards.shape[1] == rewards.shape[0], f"Rewards shape: {rewards.shape}"
    grid_size = rewards.shape[0]
    ax.set_xticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    ax.set_yticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    positive_rewards = rewards > 0.01
    negative_rewards = rewards < -0.01

    neutral_rewards = np.isclose(rewards, 0)
    canvas = np.ones((rewards.shape[0], rewards.shape[1], 4))
    # For positive rewards: blue colors (cool)
    canvas[positive_rewards, :] = (0.0, 0.5, 0.0, 1.0)  # Blue

    # For negative rewards: red colors (warm)
    canvas[negative_rewards, :] = (0.5, 0.0, 0.0, 1.0)  # Red

    # For neutral rewards: white/light gray
    canvas[neutral_rewards, :] = (0.75, 0.75, 0.75, 1.0)  # Light gray
    ax.imshow(canvas)
    ax.set_title(name)
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Episode")


def plot_cumulative_rewards(rewards, name, color, ax=None):
    assert rewards.ndim == 2, f"Rewards shape: {rewards.shape}"
    assert rewards.shape[1] == rewards.shape[0], f"Rewards shape: {rewards.shape}"
    grid_size = rewards.shape[0]
    ax.set_xticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    # ax.set_yticks(np.arange(grid_size), labels=np.arange(grid_size) + 1)
    sum_per_episode = np.sum(rewards, axis=1)
    xs = np.arange(sum_per_episode.shape[0])
    # convert rgba color to matplotlib color
    ax.plot(xs, sum_per_episode, color=color, label=name)
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Cumulative Rewards")
    ax.legend()


def convert_to_legible_name(name, ndx):
    # Add uppercase to the first letter of each word
    return " ".join(word.capitalize() for word in name.split("_")) + f" ({ndx})"


def load_config(path: Path):
    with open(path / "config.yaml", "r") as f:
        return omegaconf.OmegaConf.load(f)


class GameTrackerVisualization:
    def __init__(self, path: Path):
        self.path = path
        self.config = load_config(path)
        self.num_actions_per_resource = len(self.config.actions_to_costs)
        self.num_players = self.config.num_players
        self.num_resources = self.config.num_resources

        self.players_absolute_actions = {
            player_ndx: pd.read_csv(path / f"player_{player_ndx}_absolute_actions.csv")
            for player_ndx in range(self.num_players)
        }
        self.players_rewards = {
            player_ndx: pd.read_csv(path / f"player_{player_ndx}_rewards.csv")
            for player_ndx in range(self.num_players)
        }
        self.resource_to_player_actions = {}
        for resource_ndx in range(self.config.num_resources):
            self.resource_to_player_actions[resource_ndx] = {}
            for player_ndx in range(self.num_players):
                self.resource_to_player_actions[resource_ndx][player_ndx] = pd.read_csv(
                    path / f"resource_{resource_ndx}_player_{player_ndx}_actions.csv"
                )
        self.resource_owners = {
            ndx: pd.read_csv(path / f"resource_{ndx}_owner.csv")
            for ndx in range(self.config.num_resources)
        }
        self.agent_ndx_to_name = {
            ndx: convert_to_legible_name(name, ndx)
            for ndx, name in self.config.agent_ndx_to_name.items()
        }

    def plot(self):
        num_rows = self.num_resources + 1
        num_cols = self.num_players + 1
        fig, axs = plt.subplots(
            num_rows, num_cols, figsize=(5.5 * num_cols, 5 * num_rows)
        )
        for resource_ndx in range(num_rows - 1):
            resource_per_player_actions = self.resource_to_player_actions[resource_ndx]
            players_actions = []
            for player_ndx in range(self.num_players):
                current_resource_current_player_actions = remove_episode_ndx(
                    resource_per_player_actions[player_ndx]
                ).values
                plot_actions(
                    current_resource_current_player_actions,
                    resource_ndx,
                    num_actions_per_resource=self.num_actions_per_resource,
                    name=f"Player {self.agent_ndx_to_name[player_ndx]} Actions",
                    ax=axs[resource_ndx, player_ndx],
                )
                players_actions.append(current_resource_current_player_actions)
            assert self.num_players == 2, "Only 2 players are supported for now"
            plot_resource_status(
                players_actions[1],
                players_actions[0],
                remove_episode_ndx(self.resource_owners[resource_ndx]),
                resource_ndx,
                axs[resource_ndx, -1],
            )
        for player_ndx in range(self.num_players):
            plot_rewards(
                remove_episode_ndx(self.players_rewards[player_ndx]),
                f"Player {self.agent_ndx_to_name[player_ndx]} Rewards",
                axs[num_rows - 1, player_ndx],
            )
            plot_cumulative_rewards(
                remove_episode_ndx(self.players_rewards[player_ndx]).values,
                f"Player {self.agent_ndx_to_name[player_ndx]}",
                None,
                axs[num_rows - 1, -1],
            )
        axs[num_rows - 1, -1].set_title("Cumulative Rewards")
        fig.suptitle(self.path.name)
        fig.tight_layout()
        plt.show()
