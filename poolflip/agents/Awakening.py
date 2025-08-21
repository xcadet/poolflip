import math
import random

import numpy as np

from poolflip.agents.Agent import Agent
from poolflip.utils import ACTION_FLIP, ACTION_SLEEP


class AwakeningAgent(Agent):
    """
    An agent that flips with increasing probability over time since its last action.

    The flip probability follows an exponential cumulative distribution:
    P(flip) = 1 - exp(-awakening_rate * time_since_last_awakening).

    Parameters:
    ----------
    awakening_rate : float
        Controls how quickly the flip probability grows over time.
    """

    def __init__(self, awakening_rate: float = 0.1):
        self.time_since_last_awakening = 0
        self.awakening_rate = awakening_rate

    def get_action(self, observation: np.ndarray[float]) -> int:
        # Compute awakening probability based on exponential decay
        prob_awakening = 1 - math.exp(
            -self.awakening_rate * self.time_since_last_awakening
        )

        if random.random() < prob_awakening:
            self.time_since_last_awakening = 0
            return ACTION_FLIP
        else:
            self.time_since_last_awakening += 1
            return ACTION_SLEEP

    def reset(self):
        self.time_since_last_awakening = 0

    def __repr__(self):
        return f"AwakeningAgent(awakening_rate={self.awakening_rate})"
