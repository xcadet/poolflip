import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pettingzoo import ParallelEnv


def create_csv_file(filename: str, headers: List[str]):
    with open(filename, "w") as f:
        f.write(",".join(headers) + "\n")


class ResourcesOwnerSaver:
    def __init__(self, root: Path, num_resources: int, num_steps: int):
        self.root = root
        self.num_resources = num_resources
        self.num_steps = num_steps
        self.resource_ndx_to_file = {
            resource_ndx: root / f"resource_{resource_ndx}_owner.csv"
            for resource_ndx in range(num_resources)
        }
        self.storage = {resource_ndx: [] for resource_ndx in range(num_resources)}

        header = ["episode_ndx"] + [f"step_{step_ndx}" for step_ndx in range(num_steps)]
        for filename in self.resource_ndx_to_file.values():
            create_csv_file(filename, header)

    def store(self, resource_ndx: int, owner: int):
        self.storage[resource_ndx].append(owner)

    def clear(self):
        self.storage = {resource_ndx: [] for resource_ndx in range(self.num_resources)}

    def save(self, episode_ndx: int):
        for resource_ndx, file in self.resource_ndx_to_file.items():
            with open(file, "a") as f:
                f.write(
                    f"{episode_ndx},{','.join(map(str, self.storage[resource_ndx]))}\n"
                )


class RewardsSaver:
    def __init__(self, root: Path, agents: List[str], num_steps: int):
        self.root = root
        self.agents = agents
        self.num_steps = num_steps
        self.player_to_rewards_file = {
            player: root / f"player_{player}_rewards.csv" for player in agents
        }
        self.storage = {player: [] for player in agents}
        header = ["episode_ndx"] + [f"step_{step_ndx}" for step_ndx in range(num_steps)]
        for filename in self.player_to_rewards_file.values():
            create_csv_file(filename, header)

    def store(self, player: str, reward: float):
        assert player in self.agents
        self.storage[player].append(reward)

    def clear(self):
        self.storage = {player: [] for player in self.agents}

    def save(self, episode_ndx: int):
        for player in self.agents:
            with open(self.player_to_rewards_file[player], "a") as f:
                f.write(f"{episode_ndx},{','.join(map(str, self.storage[player]))}\n")


class ActionsSaver:
    def __init__(
        self, root: Path, agents: List[str], resources: List[str], num_steps: int
    ):
        self.root = root
        self.agents = agents
        self.resources = resources
        self.num_steps = num_steps
        self.player_to_global_actions_file = {
            player: root / f"player_{player}_global_actions.csv" for player in agents
        }
        # self.player_to_resource_action_files = {player: {resource: root / f"player_{player}_resource_{resource}_action.csv" for resource in resources} for player in agents}
        self.storage = {player: [] for player in agents}
        header = ["episode_ndx"] + [f"step_{step_ndx}" for step_ndx in range(num_steps)]
        for filename in self.player_to_global_actions_file.values():
            create_csv_file(filename, header)

    def store(self, player: str, action: int):
        assert player in self.agents
        self.storage[player].append(action)

    def clear(self):
        self.storage = {player: [] for player in self.agents}

    def save(self, episode_ndx: int):
        for player in self.agents:
            with open(self.player_to_global_actions_file[player], "a") as f:
                f.write(f"{episode_ndx},{','.join(map(str, self.storage[player]))}\n")


class ObservationsSaver:
    def __init__(self, root: Path, agents: List[str], num_steps: int):
        self.root = root
        self.agents = agents
        self.num_steps = num_steps
        self.player_to_observations_file = {
            player: root / f"player_{player}_observations.json" for player in agents
        }
        self.storage = {player: [] for player in agents}

    def store(self, player: str, observation: np.ndarray):
        assert player in self.agents
        # Convert numpy array to list for JSON serialization
        obs_list = observation.tolist()
        self.storage[player].append(obs_list)

    def clear(self):
        self.storage = {player: [] for player in self.agents}

    def save(self, episode_ndx: int):
        for player in self.agents:
            # Load existing data if file exists
            filepath = self.player_to_observations_file[player]
            if filepath.exists():
                with open(filepath, "r") as f:
                    existing_data = json.load(f)
            else:
                existing_data = {}

            # Add current episode data
            existing_data[str(episode_ndx)] = self.storage[player]

            # Save back to file
            with open(filepath, "w") as f:
                json.dump(existing_data, f, indent=2)


class ExperimentSaverParallelWrapper(ParallelEnv):
    """
    Wraps a PettingZoo ParallelEnv and saves per-episode data to disk.
    """

    def __init__(
        self,
        env: ParallelEnv,
        save_dir: Path,
        save_on_reset: bool = True,
    ):
        """
        :param env: the underlying PettingZoo parallel environment
        :param save_dir: directory where files will be written
        :param file_prefix: prefix for each saved file (will append _{episode_num}.json)
        :param save_on_reset: if True, dump the previous episode's data when reset() is called;
                              otherwise you can call .save() manually.
        """
        # Bind the variables
        self.env = env
        self.save_dir = save_dir
        self.save_on_reset = save_on_reset

        # Handle save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.resources_owner_saver = ResourcesOwnerSaver(
            save_dir, self.env.num_resources, self.env.max_num_steps
        )
        self.rewards_saver = RewardsSaver(
            save_dir, self.env.possible_agents, self.env.max_num_steps
        )
        self.actions_saver = ActionsSaver(
            save_dir,
            self.env.possible_agents,
            self.env.resources,
            self.env.max_num_steps,
        )
        # self.observations_saver = ObservationsSaver(
        #     save_dir,
        #     self.env.possible_agents,
        #     self.env.max_num_steps,
        # )

        # episode counter starts at -1 so first episode is 0
        self.episode_num = -1

    def reset(self, seed: Optional[int] = None, **kwargs) -> Dict[str, Any]:
        # Save previous episode if needed
        if self.episode_num >= 0:  # Changed from > 0 to >= 0
            self.save()
        # bump episode count
        self.episode_num += 1
        # clear buffer
        self._reset_buffer()
        self.resources_owner_saver.clear()
        self.rewards_saver.clear()
        self.actions_saver.clear()
        # self.observations_saver.clear()
        # delegate to env
        observations, infos = self.env.reset(seed=seed, **kwargs)
        return observations, infos

    def _reset_buffer(self):
        self.episode_data = {}

    def step(
        self, actions: Dict[str, Any]
    ) -> Tuple[
        Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, Dict[str, Any]]
    ]:
        """
        Takes a parallel step.
        Returns (obs, rewards, dones, truncations, infos) as usual.
        """
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        for agent in self.env.possible_agents:
            self.rewards_saver.store(agent, rewards[agent])
            self.actions_saver.store(agent, actions[agent])
            # self.observations_saver.store(agent, observations[agent])
        for resource_ndx in range(self.env.num_resources):
            self.resources_owner_saver.store(
                resource_ndx, self.env.resources[resource_ndx].owner
            )
        return observations, rewards, terminations, truncations, infos

    def save(self):
        """
        Dump the buffered data to a JSON file.
        You can change to np.savez, pickle, CSV, etc.
        """
        self.resources_owner_saver.save(self.episode_num)
        self.rewards_saver.save(self.episode_num)
        self.actions_saver.save(self.episode_num)
        # self.observations_saver.save(self.episode_num)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        # make sure to save any unwritten data
        if self.episode_data:
            self.save()
        return self.env.close()

    def seed(self, seed: Optional[int] = None):
        return self.env.seed(seed)

    @property
    def observation_spaces(self):
        return self.env.observation_spaces

    @property
    def action_spaces(self):
        return self.env.action_spaces

    @property
    def possible_agents(self):
        return self.env.possible_agents

    @property
    def agents(self):
        return self.env.agents

    def __getattr__(self, name):
        return getattr(self.env, name)
