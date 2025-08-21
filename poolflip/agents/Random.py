import numpy as np

from poolflip.agents.Agent import Agent


class RandomAgent(Agent):
    def __init__(self, action_space_size: int):
        self.action_space = np.arange(action_space_size)

    def get_action(self, observation):
        return np.random.choice(self.action_space)

    def reset(self):
        pass
