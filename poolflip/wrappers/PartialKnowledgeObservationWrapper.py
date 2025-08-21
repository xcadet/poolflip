import gymnasium as gym
import numpy as np


def extract_knowledge_from_sub_observations(
    sub_obs: np.ndarray,
    idx: int,
    times_since_known_ownership: np.ndarray,
    times_since_known_takeover: np.ndarray,
) -> np.ndarray:
    # Ownership: reset to 0 on direct observation, else increment if previously known
    if sub_obs[0] == 1:
        times_since_known_ownership[idx] = 0
    else:
        if times_since_known_ownership[idx] != -1:
            times_since_known_ownership[idx] += 1
        if sub_obs[0] == 0 and sub_obs[1] == -1:
            times_since_known_takeover[idx] = 0
    # Takeover: update to observed time if provided, else increment if previously known
    if sub_obs[1] != -1:
        times_since_known_takeover[idx] = sub_obs[1]
    elif times_since_known_takeover[idx] != -1:
        times_since_known_takeover[idx] += 1

    # If we just played an don't have the resource then we know that the opponent has it.
    # times_since_known_takeover[idx] = 0

    return np.array(
        [
            times_since_known_ownership[idx],
            times_since_known_takeover[idx],
        ],
        dtype=int,
    )


class PartialKnowledgeObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.num_resources = env.num_resources
        # Initialize arrays of length num_resources with -1 for each agent
        self.times_since_known_ownership = {
            agent_ndx: np.full(self.num_resources, -1, dtype=int)
            for agent_ndx in env.agent_indices
        }
        self.times_since_known_takeover = {
            agent_ndx: np.full(self.num_resources, -1, dtype=int)
            for agent_ndx in env.agent_indices
        }
        # Observation: two values per resource
        self.observation_space = gym.spaces.Box(
            low=-1,
            high=100_000_000,
            shape=(2 * self.num_resources,),
            dtype=float,
        )
        # Store the last raw observations
        self._last_raw_observations = None
        self._last_transformed_observations = None
        self.reset()

    def observation(self, observation):
        # Store the raw observations
        self._last_raw_observations = observation

        # Handle both dictionary and array input formats
        assert isinstance(observation, dict) or isinstance(
            observation, np.ndarray
        ), f"Invalid observation type: {type(observation)}"
        if isinstance(observation, dict):
            # The observation is a dictionary mapping agent indices to their observations
            # We need to transform observations for all agents but only return the dynamic agent's
            transformed_observations = {}
            for agent_ndx, obs in observation.items():
                obs = np.asarray(obs)
                assert obs.shape == (
                    2 * self.num_resources,
                ), f"Invalid observation length: {obs.shape[0]}"

                transformed = np.zeros_like(obs, dtype=float)
                for idx in range(self.num_resources):
                    sub = obs[2 * idx : 2 * idx + 2]
                    transformed[
                        2 * idx : 2 * idx + 2
                    ] = extract_knowledge_from_sub_observations(
                        sub,
                        idx,
                        self.times_since_known_ownership[agent_ndx],
                        self.times_since_known_takeover[agent_ndx],
                    )

                assert (
                    transformed.shape == obs.shape
                ), f"Invalid transformed observation length: {transformed.shape[0]}"
                transformed_observations[agent_ndx] = transformed

            # Store the transformed observations for all agents
            self._last_transformed_observations = transformed_observations
            self.env.last_transformed_observations = transformed_observations

            # Return only the observation for the dynamic agent by default
            dynamic_agent_ndx = self.env.agent_name_to_ndx[self.env.id_of_dynamic_agent]
            return transformed_observations[dynamic_agent_ndx]
        else:
            # Handle array input (likely from RLlib's observation space check)
            obs = np.asarray(observation)
            assert obs.shape == (
                2 * self.num_resources,
            ), f"Invalid observation length: {obs.shape[0]}"

            # For array input, we'll just return it as is since this is likely
            # just RLlib checking the observation space
            return obs

    def get_transformed_observation_for_agent(self, agent_ndx: int) -> np.ndarray:
        """
        Get the transformed observation for a specific agent.

        Args:
            agent_ndx: The index of the agent to get the observation for

        Returns:
            The transformed observation for the specified agent
        """
        if self._last_transformed_observations is None:
            # If we haven't transformed observations yet, do it now
            self.observation(self._last_raw_observations)
        return self._last_transformed_observations[agent_ndx]

    def get_all_transformed_observations(self) -> dict:
        """
        Get all transformed observations for all agents.

        Returns:
            A dictionary mapping agent indices to their transformed observations.
        """
        if self._last_transformed_observations is None:
            # If we haven't transformed observations yet, do it now
            self.observation(self._last_raw_observations)
        return self._last_transformed_observations

    def reset(self, **kwargs):
        # Reset counters on environment reset for all agents
        for agent_ndx in self.env.agent_indices:
            self.times_since_known_ownership[agent_ndx].fill(-1)
            self.times_since_known_takeover[agent_ndx].fill(-1)
        return super().reset(**kwargs)


def create_one_hot_vector(value: int, max_memory: int) -> np.ndarray:
    """
    Create a one-hot vector representation of a value.

    Args:
        value: The value to encode (-1 for unknown, or a positive integer)
        max_memory: Maximum memory length to consider

    Returns:
        A one-hot vector of length max_memory + 1
    """
    assert value >= -1, f"Value must be >= -1, got {value}"
    # Create a vector of zeros with length max_memory + 1
    # First position (0) represents unknown state (-1)
    # Positions 1 to max_memory represent time steps 0 to max_memory-1
    one_hot = np.zeros(max_memory + 1, dtype=float)

    if value == -1:
        # Unknown state
        one_hot[0] = 1
    else:
        # Known state - clamp to max_memory
        # We need to ensure the index is within bounds (0 to max_memory)
        # For a value of 0, we want index 1
        # For a value of max_memory, we want index max_memory
        # So we add 1 to the value, but ensure it doesn't exceed max_memory
        clamped_value = min(value, max_memory - 1)
        one_hot[clamped_value + 1] = 1

    return one_hot


class PartialKnowledgeObservationWrapperV2(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, max_memory: int):
        super().__init__(env)
        self.max_memory = max_memory
        self.num_resources = env.num_resources
        # Initialize arrays of length num_resources with -1 for each agent
        self.times_since_known_ownership = {
            agent_ndx: np.full(self.num_resources, -1, dtype=int)
            for agent_ndx in env.agent_indices
        }
        self.times_since_known_takeover = {
            agent_ndx: np.full(self.num_resources, -1, dtype=int)
            for agent_ndx in env.agent_indices
        }

        # Observation: two one-hot vectors per resource, each of length max_memory + 1
        # Total shape: (2 * num_resources * (max_memory + 1),)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(2 * self.num_resources * (self.max_memory + 1),),
            dtype=float,
        )
        self.reset()

    def observation(self, observation):
        # The observation is a dictionary mapping agent indices to their observations
        # We need to transform observations for all agents but only return the dynamic agent's
        transformed_observations = {}
        for agent_ndx, obs in observation.items():
            obs = np.asarray(obs)
            assert obs.shape == (
                2 * self.num_resources,
            ), f"Invalid observation length: {obs.shape[0]}"

            # First, get the scalar values as before
            scalar_values = np.zeros((2 * self.num_resources,), dtype=int)
            for idx in range(self.num_resources):
                sub = obs[2 * idx : 2 * idx + 2]
                scalar_values[
                    2 * idx : 2 * idx + 2
                ] = extract_knowledge_from_sub_observations(
                    sub,
                    idx,
                    self.times_since_known_ownership[agent_ndx],
                    self.times_since_known_takeover[agent_ndx],
                )

            # Then convert to one-hot vectors
            one_hot_size = self.max_memory + 1
            transformed = np.zeros(2 * self.num_resources * one_hot_size, dtype=float)

            for idx in range(2 * self.num_resources):
                start_idx = idx * one_hot_size
                end_idx = start_idx + one_hot_size
                transformed[start_idx:end_idx] = create_one_hot_vector(
                    scalar_values[idx], self.max_memory
                )

            assert transformed.shape == (
                2 * self.num_resources * (self.max_memory + 1),
            ), f"Invalid transformed observation length: {transformed.shape[0]}"
            transformed_observations[agent_ndx] = transformed

        # Store the transformed observations for all agents
        self._last_transformed_observations = transformed_observations
        self.env.last_transformed_observations = transformed_observations
        # Return only the observation for the dynamic agent by default
        dynamic_agent_ndx = self.env.agent_name_to_ndx[self.env.id_of_dynamic_agent]
        return transformed_observations[dynamic_agent_ndx]

    def get_observation_for_agent(self, agent_ndx: int) -> np.ndarray:
        """Get the transformed observation for a specific agent."""
        return self._last_transformed_observations[agent_ndx]

    def reset(self, **kwargs):
        # Reset counters on environment reset for all agents
        for agent_ndx in self.env.agent_indices:
            self.times_since_known_ownership[agent_ndx].fill(-1)
            self.times_since_known_takeover[agent_ndx].fill(-1)
        fake_observation = {
            agent_ndx: np.zeros((2 * self.num_resources,), dtype=int)
            for agent_ndx in self.env.agent_indices
        }
        self.observation(fake_observation)
        return super().reset(**kwargs)
