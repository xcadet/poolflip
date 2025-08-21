from poolflip.agents.Agent import Agent
from poolflip.utils import ACTION_SLEEP


class SleepAgent(Agent):
    def __init__(self):
        pass

    def get_action(self, observation):
        return ACTION_SLEEP

    def reset(self):
        pass

    def __repr__(self):
        return "SleepAgent"
