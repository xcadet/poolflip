import numpy as np

from poolflip.agents.Agent import Agent
from poolflip.utils import (
    ACTION_FLIP,
    ACTION_SLEEP,
)
from poolflip.utils import sleep_flip_check_action_resolution


class PeriodicAgent(Agent):
    """
    An agent that flips periodically after an optional initial delay.

    Parameters:
    - phase (int): Number of steps between flips after the initial delay.
    - delay (int | None): Optional number of steps to wait before the first flip.
                          If None, the delay is randomly chosen in [0, phase).
    """

    def __init__(self, phase: int, delay: int | None = None, num_resources: int = 1):
        self.phase = phase
        self.delay = delay
        self.num_resources = num_resources
        self.time_until_next_flip = self._get_initial_time_until_next_flip()
        self.last_delay = self.time_until_next_flip  # For display/debugging
        self.current_resource_ndx = self.get_init_resource_ndx()

    def _get_initial_time_until_next_flip(self):
        # If delay is not provided, randomly stagger the initial flip
        return np.random.randint(self.phase) if self.delay is None else self.delay

    def get_init_resource_ndx(self):
        return np.random.randint(self.num_resources)

    def _owns_resource(self, observation: np.ndarray[float]) -> bool:
        assert len(observation) == 2, f"Observation must be 1D, got {len(observation)}"
        assert self._has_knowledge(observation)
        assert observation[0] in [
            0,
            1,
        ], f"Observation must be 0 or 1, got {observation[0]}"
        return observation[0] == 1

    def _has_knowledge(self, observation: np.ndarray[float]) -> bool:
        return np.any(observation != -1)

    def _reset_time_until_next_flip(self):
        self.time_until_next_flip = self.phase - 1

    def _should_flip(self) -> bool:
        return self.time_until_next_flip <= 0

    def _decrement_time_until_next_flip(self):
        self.time_until_next_flip -= 1

    def get_action(self, observation: np.ndarray[float]) -> int:
        """
        Returns the action for the current step:
        - ACTION_FLIP if it's time to flip
        - ACTION_SLEEP otherwise
        """
        assert (
            len(observation) == self.num_resources * 2
        ), f"Observation must be {self.num_resources}D, got {len(observation)}"
        action = ACTION_SLEEP
        current_target = self.current_resource_ndx
        if self._should_flip():
            self._reset_time_until_next_flip()
            action = ACTION_FLIP
            self.update_resource_ndx()
        else:
            self._decrement_time_until_next_flip()
        return sleep_flip_check_action_resolution(action, current_target)

    def update_resource_ndx(self):
        self.current_resource_ndx = (self.current_resource_ndx + 1) % self.num_resources
        # print(f"Updating resource ndx to {self.current_resource_ndx} while there are {self.num_resources} resources")

    def reset(self):
        """
        Resets the agent for a new game/episode.
        Generates a new initial delay if delay is None.
        """
        self.time_until_next_flip = self._get_initial_time_until_next_flip()
        self.current_resource_ndx = self.get_init_resource_ndx()
        self.last_delay = self.time_until_next_flip

    def __repr__(self):
        """
        Returns a string describing the flip schedule based on current phase and delay.
        """
        potential_plays = [self.last_delay + self.phase * i for i in range(5)]
        return f"PeriodicAgent(phase={self.phase}, delay={self.delay}) should play on {potential_plays}"
