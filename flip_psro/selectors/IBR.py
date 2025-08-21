from typing import List, Tuple
from flip_psro.selectors.ProbabilitySelector import ProbabilitySelector
import mlflow


class IBRSelector(ProbabilitySelector):
    """Selector that cycles through opponents every k calls."""

    def __init__(self, k: int = 1):
        """
        Initialize the stepped round-robin selector.

        Args:
            k: Number of calls before advancing to the next opponent
        """
        super().__init__("cycle")
        self.k = k
        self._call_count = 0
        self._index = 0

    def compute_probabilities(
        self, eval_results: List[Tuple[str, str]], **kwargs
    ) -> List[float]:
        """
        Assign probability 1.0 to a single opponent, advancing every k calls.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples
            **kwargs: Not used

        Returns:
            List of probabilities (1.0 for selected, 0.0 for others)
        """
        n = len(eval_results)
        if n == 0:
            return []

        selected_index = self._index % n
        probabilities = [1.0 if i == selected_index else 0.0 for i in range(n)]

        self._call_count += 1
        if self._call_count >= self.k:
            self._call_count = 0
            self._index += 1

        return probabilities

    def register_mlflow_tags(self):
        mlflow.set_tag("probability_selector", "cycle")
        mlflow.set_tag("cycle_k", self.k)
