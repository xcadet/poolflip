from typing import List, Tuple
from flip_psro.selectors.ProbabilitySelector import ProbabilitySelector
import numpy as np


class UniformSelector(ProbabilitySelector):
    """Selector that returns uniform probabilities."""

    def __init__(self):
        super().__init__("uniform")

    def compute_probabilities(
        self, eval_results: List[Tuple[str, str]], **kwargs
    ) -> List[float]:
        """Return uniform probabilities for all attackers.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples
            **kwargs: Not used

        Returns:
            List of uniform probabilities
        """
        n_attackers = len(eval_results)
        return (np.ones(n_attackers) / n_attackers).tolist()
