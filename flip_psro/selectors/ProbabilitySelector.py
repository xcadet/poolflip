from abc import ABC, abstractmethod
from typing import List, Tuple
import mlflow


class ProbabilitySelector(ABC):
    """Base class for probability selectors."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compute_probabilities(
        self, eval_results: List[Tuple[str, str]], **kwargs
    ) -> List[float]:
        """Compute attacker probabilities based on evaluation results.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples
            **kwargs: Additional arguments specific to the selector

        Returns:
            List of normalized attacker probabilities
        """
        pass

    def register_mlflow_tags(self) -> None:
        mlflow.set_tag("probability_selector", self.name)

    def setup(self) -> None:
        pass
