import numpy as np

from poolflip.agents.Periodic import PeriodicAgent
from poolflip.utils import ACTION_FLIP, ACTION_SLEEP, sleep_flip_check_action_resolution


class BurstAgent(PeriodicAgent):
    """
    An agent that, after waiting for its delay or phase, performs a burst of FLIP actions.

    Parameters:
    - phase (int): Number of steps between bursts (after a full burst finishes).
    - delay (int | None): Initial delay before the first burst. If None, random in [0, phase).
    - burst (int): Number of consecutive FLIP actions when the burst starts.
    """

    def __init__(
        self,
        phase: int,
        delay: int | None = None,
        burst: int = 4,
        num_resources: int = 1,
    ):
        super().__init__(phase, delay, num_resources)
        self.burst = burst
        self.burst_counter = 0

    def get_action(self, observation: np.ndarray[float]) -> int:
        if self.burst_counter > 0:
            self.burst_counter -= 1
            action = sleep_flip_check_action_resolution(
                ACTION_FLIP, self.current_resource_ndx
            )
            if self.burst_counter == 0:
                self._reset_time_until_next_flip()
                self.update_resource_ndx()
            return action

        if self._should_flip():
            self.burst_counter = self.burst - 1  # flip now, then burst-1 more
            action = sleep_flip_check_action_resolution(
                ACTION_FLIP, self.current_resource_ndx
            )
            if (
                self.burst_counter == 0
            ): 
                self._reset_time_until_next_flip()
            return action

        self._decrement_time_until_next_flip()
        return sleep_flip_check_action_resolution(
            ACTION_SLEEP, self.current_resource_ndx
        )

    def _should_flip(self) -> bool:
        return self.time_until_next_flip == 0

    def _decrement_time_until_next_flip(self):
        if self.time_until_next_flip > 0:
            self.time_until_next_flip -= 1
        elif self.burst_counter == 0:
            self._reset_time_until_next_flip()  # Only reset after burst ends

    def _reset_time_until_next_flip(self):
        self.time_until_next_flip = self.phase - 1

    def reset(self):
        super().reset()
        self.burst_counter = 0

    def __repr__(self):
        return f"BurstAgent(phase={self.phase}, delay={self.delay}, burst={self.burst})"
