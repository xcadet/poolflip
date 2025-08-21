import gymnasium as gym
import numpy as np


class FullKnowledgeOneHotObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-1, high=100_000_000, shape=((env.max_steps) + (2 * env.num_resources),)
        )

    def observation(self, observation):
        assert (
            len(observation) == 2 * self.env.num_resources
        ), f"Invalid observation length: {len(observation)}"
        num_entries_per_observation = 2
        num_resources = len(observation) // num_entries_per_observation
        all_transformed_observations = []
        one_hot_time_step = np.zeros(self.env.max_steps)
        one_hot_time_step[self.env.time_step - 1] = 1
        all_transformed_observations.append(one_hot_time_step)
        for ndx in range(num_resources):
            one_hot_owner = np.zeros(2)
            one_hot_owner[self.env.resources[ndx].owner] = 1
            all_transformed_observations.append(one_hot_owner)
        transformed_observation = np.concatenate(all_transformed_observations)
        assert len(transformed_observation) == (
            self.env.max_steps + 2 * self.env.num_resources
        ), f"Invalid transformed observation length: {len(transformed_observation)}"
        return transformed_observation

    def reset(self, **kwargs):
        # print("Reset has been called")
        self.times_since_known_ownership = {
            ndx: -1 for ndx in range(self.env.num_resources)
        }
        self.times_since_known_takeover = {
            ndx: -1 for ndx in range(self.env.num_resources)
        }
        return super().reset(**kwargs)
