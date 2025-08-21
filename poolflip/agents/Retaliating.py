import numpy as np
from poolflip.agents.Periodic import PeriodicAgent


class RetaliatingAgent(PeriodicAgent):
    """
    A periodic agent that adapts its flip interval based on opponent behavior.

    If the opponent is aggressive, it tightens its phase (plays more
    frequently). If the opponent is passive, it relaxes its phase (plays less
    frequently).

    The phase is bounded between half and the original phase.
    """

    def __init__(self, phase: int, delay: int, debug: bool = False):
        super().__init__(phase, delay)
        self.original_phase = phase
        self.min_phase = max(1, phase // 2)
        self.max_phase = phase
        self.steps_since_own_flip = -1
        self.debug = debug
        self._abs_step = 0
        self._mem_owns_resource = []
        self._mem_steps_since_opponent_flip = []
        self._mem_actions = []

    def _should_tighten(
        self, previous_self_knowledge: int, steps_since_opponent_flip: int
    ) -> bool:
        if previous_self_knowledge == -1:
            # We just played — opponent had it already
            return steps_since_opponent_flip >= 0

        if previous_self_knowledge >= 0 and steps_since_opponent_flip >= 0:
            # We both already played
            if previous_self_knowledge >= steps_since_opponent_flip:
                return True
            # NOTE: opponent played immediately after us
            if steps_since_opponent_flip == previous_self_knowledge + 1:
                return True

    def _should_relax(
        self, previous_self_knowledge: int, steps_since_opponent_flip: int
    ) -> bool:
        return (
            previous_self_knowledge >= 0
            and steps_since_opponent_flip > previous_self_knowledge
            and self.phase < self.max_phase
        )

    def _tighten_phase(self):
        old_phase = self.phase
        self.phase = max(self.min_phase, self.phase - 1)
        self.time_until_next_flip = min(self.time_until_next_flip, self.phase - 1)
        if self.debug:
            print(f"Tightening phase: {old_phase} → {self.phase}")

    def _relax_phase(self):
        old_phase = self.phase
        self.phase = min(self.max_phase, self.phase + 1)
        self.time_until_next_flip = max(self.time_until_next_flip, self.phase - 1)
        if self.debug:
            print(f"Relaxing phase: {old_phase} → {self.phase}")

    def _update_memory(self, owns_resource: bool):
        if owns_resource:
            self.steps_since_own_flip = 0
        elif self.steps_since_own_flip >= 0:
            self.steps_since_own_flip += 1

    def get_action(self, observation: np.ndarray) -> int:
        assert len(observation) == 2

        owns_resource = False
        steps_since_opponent_flip = -1
        if self._has_knowledge(observation):
            owns_resource = self._owns_resource(observation)
            steps_since_opponent_flip = observation[1].item()
            before_updated = self.steps_since_own_flip

            if self.debug:
                print(f"abs_step: {self._abs_step}")
                print(f"steps_since_opponent_flip: {steps_since_opponent_flip}")
                print(f"self.steps_since_own_flip: {self.steps_since_own_flip}")
                print(f"before_updated: {before_updated}")
            if self._should_tighten(before_updated, steps_since_opponent_flip):
                self._tighten_phase()
            elif self._should_relax(before_updated, steps_since_opponent_flip):
                self._relax_phase()
        self._update_memory(owns_resource)

        self._abs_step += 1
        self._mem_owns_resource.append(self.steps_since_own_flip)
        self._mem_steps_since_opponent_flip.append(steps_since_opponent_flip)
        action = super().get_action(observation)
        self._mem_actions.append(action)
        return action

    def reset(self):
        super().reset()
        self.steps_since_own_flip = -1
        self.phase = self.original_phase
        self._abs_step = 0

    def __repr__(self):
        return f"RetaliatingAgent(phase={self.phase}, delay={self.delay})"
