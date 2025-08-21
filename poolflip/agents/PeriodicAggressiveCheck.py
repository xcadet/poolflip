import numpy as np

from poolflip.utils import sleep_flip_check_action_resolution
from poolflip.agents.PeriodicCheck import PeriodicCheckAgent
from poolflip.utils import ACTION_CHECK, ACTION_FLIP, ACTION_SLEEP


class PeriodicAggressiveCheckAgent(PeriodicCheckAgent):
    """
    An aggressive periodic agent:
    - Every `phase` steps, it performs a CHECK.
    - On the step *after* a CHECK, it examines the observation.
      - If it does not control the resource, it immediately FLIPs.
    - Otherwise, it sleeps until the next scheduled CHECK.
    """

    def __init__(self, phase: int, delay: int | None = None, num_resources: int = 1):
        super().__init__(phase, delay, num_resources)

    def get_action(self, observation: np.ndarray[float]) -> int:
        # We have knowledge when we just flipped or just checked.
        action = ACTION_SLEEP
        if self._has_knowledge(observation):
            # If we do not own the resource, then on our next action we will
            # Flip
            subset_of_observation = observation[
                self.current_resource_ndx * 2 : (self.current_resource_ndx + 1) * 2
            ]
            if not self._owns_resource(subset_of_observation):
                self.next_action = ACTION_FLIP
                action = ACTION_FLIP
            else:
                self.next_action = ACTION_CHECK
                self.update_resource_ndx()
        if self._should_flip():
            self._reset_time_until_next_flip()

            action = self.next_action
            self.next_action = ACTION_CHECK
        else:
            self._decrement_time_until_next_flip()
        return sleep_flip_check_action_resolution(action, self.current_resource_ndx)

    def reset(self):
        super().reset()

    def __repr__(self):
        return (
            f"PeriodicAggressiveCheckAgent(phase={self.phase}, " f"delay={self.delay})"
        )
