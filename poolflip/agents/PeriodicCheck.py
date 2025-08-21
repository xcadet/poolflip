import numpy as np

from poolflip.agents.Periodic import PeriodicAgent
from poolflip.utils import (
    ACTION_CHECK,
    ACTION_FLIP,
    ACTION_SLEEP,
    sleep_flip_check_action_resolution,
)


class PeriodicCheckAgent(PeriodicAgent):
    """
    An agent that periodically checks resource control.

    Behavior:
    - Every `phase` steps, it takes an action.
    - Initially, it performs a CHECK.
    - If the CHECK reveals the agent does NOT control the resource,
      it will perform a FLIP in the next activation instead of another CHECK.
    - After a FLIP, it returns to checking.
    """

    def __init__(self, phase: int, delay: int | None = None, num_resources: int = 1):
        super().__init__(phase, delay, num_resources)
        self.next_action = ACTION_CHECK

    def get_action(self, observation: np.ndarray[float]) -> int:
        # We have knowledge when we just flipped or just checked.
        action = ACTION_SLEEP
        if self._has_knowledge(observation):
            # If we do not own the resource, then on our next action we will Flip
            if not self._owns_resource(observation):
                self.next_action = ACTION_FLIP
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
        self.next_action = ACTION_CHECK

    def __repr__(self):
        return f"PeriodicCheckAgent(phase={self.phase}, delay={self.delay})"
