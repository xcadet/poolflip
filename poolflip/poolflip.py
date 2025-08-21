from typing import Any, List

import numpy as np
from gymnasium import spaces
from gymnasium import spaces as gym_spaces
from gymnasium.utils import seeding as gym_seeding
from omegaconf import DictConfig
from pettingzoo import ParallelEnv
from pettingzoo.utils.wrappers import BaseParallelWrapper

from poolflip.agents import Agent
from poolflip.resource import Resource
from poolflip.utils import (
    ACTION_UNKNOWN,
    ACTION_SLEEP,
    get_resource_from_action_ndx,
    get_resource_action_from_action_ndx,
)



class ResourceActionBuilder:
    def __init__(
        self,
        num_resources: int,
        num_players: int,
        num_global_actions: int,
        num_actions_per_resource: int,
        default_action: int = ACTION_SLEEP,
    ):
        self.num_resources: int = num_resources
        self.num_players: int = num_players
        self.num_global_actions: int = num_global_actions
        self.num_actions_per_resource: int = num_actions_per_resource
        self.default_action: int = default_action

        self.max_absolute_action: int = self._compute_max_absolute_action()

    def _compute_max_absolute_action(self) -> int:
        condensed_resource_actions = (
            self.num_actions_per_resource - self.num_global_actions
        )
        return self.num_global_actions + (
            condensed_resource_actions * self.num_resources
        )

    def _compute_max_resource_action(self) -> int:
        return self.num_actions_per_resource

    def __call__(self, absolute_actions: np.ndarray[int]) -> np.ndarray[int, int]:
        """This function computes the resource actions matrix from the absolute actions vector

        Args:
            absolute_actions (np.ndarray[int]): The absolute actions vector of all players

        Returns:
            np.ndarray[int, int]: The resource actions matrix
        """
        assert (
            absolute_actions.ndim == 1
        ), f"Absolute actions must be 1-dimensional, got {absolute_actions.ndim}"
        assert absolute_actions.shape == (
            self.num_players,
        ), f"Absolute actions must have the same number of players, got {absolute_actions.shape}"
        assert np.all(
            absolute_actions != ACTION_UNKNOWN
        ), f"Absolute actions must not be the default action, got {absolute_actions}"
        assert np.all(
            absolute_actions < self.max_absolute_action
        ), f"Absolute actions must be less than the max absolute action, got {absolute_actions}"
        resource_actions = np.full(
            (self.num_resources, self.num_players), self.default_action, dtype=int
        )
        # We are going through the vector of absolute actions
        for agent_ndx, absolute_action in enumerate(absolute_actions):
            resource_ndx = get_resource_from_action_ndx(
                absolute_action, self.num_global_actions, self.num_actions_per_resource
            )
            resource_action = get_resource_action_from_action_ndx(
                absolute_action, self.num_global_actions, self.num_actions_per_resource
            )
            resource_indices = (
                np.arange(self.num_resources) if resource_ndx == -1 else [resource_ndx]
            )
            for resource_ndx in resource_indices:
                resource_actions[resource_ndx][agent_ndx] = resource_action
        assert (
            resource_actions.ndim == 2
        ), f"Resource actions must be 2-dimensional, got {resource_actions.ndim}"
        assert resource_actions.shape == (
            self.num_resources,
            self.num_players,
        ), f"Resource actions must have the same shape as the number of resources and players, got {resource_actions.shape}"
        assert np.all(
            resource_actions != ACTION_UNKNOWN
        ), f"Resource actions must not be the default action, got {resource_actions}"
        assert np.all(
            resource_actions < self.num_actions_per_resource
        ), f"Resource actions must be less than the number of actions per resource, got {resource_actions}, while the maximal resource action ndx per resource is {self.num_actions_per_resource - 1}"
        return resource_actions


class GainVectorBuilder:
    def __init__(self, num_players: int):
        self.num_players: int = num_players

    def __call__(self, resources: List[Resource]) -> np.ndarray[float]:
        num_resources: int = len(resources)
        gain_matrix = np.full(
            (num_resources, self.num_players), np.nan, dtype=np.float32
        )
        for resource_ndx, resource in enumerate(resources):
            gain_matrix[resource_ndx] = resource.get_gains()
        gain_vector = sum_per_player(gain_matrix)
        return gain_vector


class CostVectorBuilder:
    def __init__(self, num_players: int):
        self.num_players: int = num_players

    def __call__(self, resources: List[Resource]) -> np.ndarray[float]:
        num_resources: int = len(resources)
        cost_matrix = np.full(
            (num_resources, self.num_players), np.nan, dtype=np.float32
        )
        for resource_ndx, resource in enumerate(resources):
            cost_matrix[resource_ndx] = resource.get_costs()
        cost_vector = sum_per_player(cost_matrix)
        return cost_vector


def compute_reward_vector(
    gain_vector: np.ndarray[float], cost_vector: np.ndarray[float]
) -> np.ndarray[float]:
    return gain_vector - cost_vector


def compute_observation_space(resources: List[Resource]) -> int:
    return 2 * len(resources)


def compute_action_space_size(
    num_resources: int, num_global_actions: int, num_actions_per_resource: int
) -> int:
    adjusted_num_actions_per_resource: int = (
        num_actions_per_resource - num_global_actions
    )
    return num_global_actions + (adjusted_num_actions_per_resource * num_resources)


class PoolFlipEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "console"], "name": "flipit_marl"}
    upper_observation_bound = 100_000_000
    lower_observation_bound = -1

    def __init__(
        self,
        possible_agents: dict[str, Agent],
        configuration: DictConfig,
        render_mode=None,
    ):
        self.possible_agents = possible_agents
        self.agents = list(possible_agents.keys())
        self.agent_name_to_agent = possible_agents
        self.agent_name_to_index = {agent: i for i, agent in enumerate(possible_agents)}
        self.agent_index_to_name = {
            i: agent for agent, i in self.agent_name_to_index.items()
        }
        self.render_mode = render_mode
        self.configuration = configuration

        # Rebind configuration
        self.num_resources: int = self.configuration.num_resources
        self.num_players: int = self.configuration.num_players
        self.max_num_steps: int = self.configuration.max_num_steps
        self.actions_to_costs: dict[int, float] = self.configuration.actions_to_costs
        self.num_actions_per_resource: int = len(self.actions_to_costs)
        self.num_global_actions: int = (
            self.configuration.num_global_actions
        )  
        self.action_space_size: int = compute_action_space_size(
            self.num_resources, self.num_global_actions, self.num_actions_per_resource
        )

        # Internal variables
        self.np_random = None
        self.no_random_seed = None
        self.num_steps_taken: int = self._get_initial_num_steps_taken()
        self.last_obs: dict[str, Any] | None = None

        # Resources handling
        self.resources: List[Resource] = [
            Resource(
                starting_owner=self.agent_name_to_index["defender"],
                num_players=self.num_players,
                name_to_ndx=self.agent_name_to_index,
                max_steps=self.max_num_steps,
                actions_to_costs=self.actions_to_costs,
            )
            for _ in range(self.num_resources)
        ]
        self.resource_action_builder: ResourceActionBuilder = ResourceActionBuilder(
            self.num_resources,
            self.num_players,
            self.num_global_actions,
            self.num_actions_per_resource,
        )
        self.gain_vector_builder: GainVectorBuilder = GainVectorBuilder(
            self.num_players
        )
        self.cost_vector_builder: CostVectorBuilder = CostVectorBuilder(
            self.num_players
        )

    def observation_space(self, agent):
        return gym_spaces.Box(
            low=self.lower_observation_bound,
            high=self.upper_observation_bound,
            shape=(compute_observation_space(self.resources),),
        )

    def action_space(self, agent):
        return gym_spaces.Discrete(
            compute_action_space_size(
                self.num_resources,
                self.num_global_actions,
                self.num_actions_per_resource,
            )
        )

    def render(self):
        if self.render_mode == "human":
            pass
        elif self.render_mode == "console":
            pass
        else:
            raise ValueError(f"Invalid render mode: {self.render_mode}")

    def close(self):
        pass

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, self.no_random_seed = gym_seeding.np_random(seed)
        self.reset_num_steps_taken()
        for resource in self.resources:
            resource.reset()
        for agent in self.agents:
            self.agent_name_to_agent[agent].reset()
        observations = {
            agent: np.full(compute_observation_space(self.resources), -1.0)
            for agent in self.agents
        }
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray[float]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Apply actions to the environment

        Args:
            actions (dict[str, int]): The actions of the agents

        Returns:
            tuple[dict[str, np.ndarray[float]], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict[str, Any]]]: The observations, rewards, terminations, truncations, and infos
        """

        absolute_actions = self._build_absolute_actions(actions)
        resource_actions = self.resource_action_builder(absolute_actions)
        self.apply_resource_actions(resource_actions)
        gain_vector = self.gain_vector_builder(self.resources)
        cost_vector = self.cost_vector_builder(self.resources)
        reward_vector = compute_reward_vector(gain_vector, cost_vector)
        rewards: dict[str, float] = {
            agent: reward_vector[self.agent_name_to_index[agent]]
            for agent in self.agents
        }
        terminations: dict[str, bool] = {agent: False for agent in self.agents}

        self.num_steps_taken += 1
        env_truncation: bool = self.num_steps_taken > self.max_num_steps
        truncations: dict[str, bool] = {agent: env_truncation for agent in self.agents}
        observations: dict[str, np.ndarray[float]] = self._get_obs()
        self.state = observations

        infos: dict[str, dict[str, Any]] = {agent: {} for agent in self.agents}

        if env_truncation:
            self.agents = []

        if self.render_mode == "human":
            self.render()

        return observations, rewards, terminations, truncations, infos

    def _get_resource_owner_name(self, resource_ndx: int) -> str:
        resource_owner_name = self.resources[resource_ndx].owner
        assert (
            resource_owner_name in self.agent_index_to_name
        ), f"Invalid resource owner name: {resource_owner_name}"
        return self.agent_index_to_name[resource_owner_name]

    def apply_resource_actions(self, resource_actions: np.ndarray[int, int]):
        for resource_ndx, resource_action in enumerate(resource_actions):
            self.resources[resource_ndx].step(resource_action)

    def _get_obs(self):
        all_obs = {
            agent: np.concatenate(
                [
                    self.resources[i].get_knowledge_for_agent(
                        self.agent_name_to_index[agent]
                    )
                    for i in range(self.num_resources)
                ]
            )
            for agent in self.agents
        }
        self.last_obs = all_obs
        return all_obs

    def reset_num_steps_taken(self):
        self.num_steps_taken = self._get_initial_num_steps_taken()

    def _get_initial_num_steps_taken(self) -> int:
        """Return the number of steps taken when the game starts

        Returns:
            int: Should be 0
        """
        return 0

    def _build_absolute_actions(self, actions: dict[str, int]) -> np.ndarray[int]:
        """Build the absolute actions from the actions of the agents

        Args:
            actions (dict[str, int]): The actions of the agents

        Returns:
            np.ndarray[int]: The absolute actions
        """
        assert set(list(actions.keys())) == set(self.agents), "All the agent must play"
        absolute_actions: np.ndarray[int] = np.full(
            len(self.agents), ACTION_UNKNOWN, dtype=int
        )
        for agent, action in actions.items():
            agent_ndx = self.agent_name_to_index[agent]
            absolute_actions[agent_ndx] = action
        assert np.all(
            absolute_actions != ACTION_UNKNOWN
        ), "All the actions must be known"
        assert np.all(absolute_actions >= 0), "All the actions must be non-negative"
        assert np.all(
            absolute_actions < self.action_space_size
        ), "All the actions must be valid"
        return absolute_actions


class FullKnowledgeObservationWrapper(BaseParallelWrapper):
    """
    Exposes, for each agent, a vector of [time_since_last_flip, owner_index]
    for every resource in the env.
    """

    def __init__(self, env):
        super().__init__(env)
        # Build an obs_space per agent
        num_steps = env.max_num_steps
        obs_shape = (num_steps + self.env.num_resources,)
        self.observation_spaces = {
            agent: spaces.Box(
                low=self.env.lower_observation_bound,
                high=self.env.upper_observation_bound,
                shape=obs_shape,
                dtype=np.float32,
            )
            for agent in self.env.possible_agents
        }

    def reset(self, seed=None, options=None):
        # reset underlying
        observations, infos = self.env.reset(seed=seed, options=options)
        # init your own bookkeeping if needed
        self._init_tracking()
        # map observations through our converter
        return self._wrap_obs(observations), infos

    def step(self, actions):
        obs, rewards, terms, truns, infos = self.env.step(actions)
        return self._wrap_obs(obs), rewards, terms, truns, infos

    def _init_tracking(self):
        # If you want to track “time since known ownership” etc,
        # initialize your counters here.
        # e.g.:
        # self.last_flip_step = {i: 0 for i in range(self.env.num_resources)}
        pass

    def _wrap_obs(self, raw_obs):
        """Convert the dict-of-arrays raw_obs to our full-knowledge view."""
        full = {}
        for agent in raw_obs:
            full[agent] = self._make_full_obs(agent)
        return full

    def _make_full_obs(self, agent: str):
        """
        Build a single 1D array:
          [ time_since_last_flip_r0,
            owner_index_r0,
            time_since_last_flip_r1,
            owner_index_r1,
            … ]
        """
        # OneHot time
        time_since_last_flip = np.zeros(self.env.max_num_steps)
        time_since_last_flip[
            min(self.env.num_steps_taken, self.env.max_num_steps - 1)
        ] = 1
        owner = np.zeros(self.env.num_resources)
        for resource_ndx in range(len(self.env.resources)):
            # print(agent, self.env._get_resource_owner_name(resource_ndx))
            current_agent_is_owner = (
                self.env._get_resource_owner_name(resource_ndx) == agent
            )
            owner[resource_ndx] = not current_agent_is_owner
        return np.concatenate([time_since_last_flip, owner])

def sum_per_player(matrix: np.ndarray[float]) -> np.ndarray[float]:
    assert matrix.ndim == 2, f"Matrix must be 2-dimensional, got {matrix.ndim}"
    _, num_players = matrix.shape
    summed = np.sum(matrix, axis=0)
    assert summed.shape == (
        num_players,
    ), f"Summed vector must have the same number of players, got {summed.shape}"
    return summed
