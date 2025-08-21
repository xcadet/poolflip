import numpy as np

from poolflip.wrappers.PartialKnowledgeObservationWrapper import (
    create_one_hot_vector,
    extract_knowledge_from_sub_observations,
)


class PartialKnowledgeObservationWrapper:
    def __init__(self, num_resources: int, num_agents: int, max_memory: int):
        self.max_memory = max_memory
        self.num_resources = num_resources
        # Initialize arrays of length num_resources with -1 for each agent
        self.times_since_known_ownership = np.full(self.num_resources, -1, dtype=int)
        self.times_since_known_takeover = np.full(self.num_resources, -1, dtype=int)

        # Observation: two one-hot vectors per resource, each of length max_memory + 1
        # Total shape: (2 * num_resources * (max_memory + 1),)
        self.observation_space_size = 2 * self.num_resources * (self.max_memory + 1)
        self.reset()

    def observation(self, observation):
        # The observation is a dictionary mapping agent indices to their observations
        # We need to transform observations for all agents but only return the dynamic agent's
        obs = np.asarray(observation)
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
                self.times_since_known_ownership,
                self.times_since_known_takeover,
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
        return transformed

    def reset(self):
        # Reset counters on environment reset for all agents
        self.times_since_known_ownership = np.full(self.num_resources, -1, dtype=int)
        self.times_since_known_takeover = np.full(self.num_resources, -1, dtype=int)
