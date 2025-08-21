from typing import List, Tuple
from flip_psro.selectors.ProbabilitySelector import ProbabilitySelector
from flip_psro.helmets.run_helmet import run_helmet
import mlflow
from flip_psro.selectors.common import softmax_weights


def _get_win_rate(run_id: str, threshold_as_percentage: float) -> float:
    """Get win rate for a run.

    Args:
        run_id: MLflow run ID
        threshold_as_percentage: Threshold as percentage

    Returns:
        Win rate as percentage
    """
    return run_helmet(
        run_id=run_id,
        helmet_name="defender_win_rate_by_ownership",
        helmet_args={
            "output_format": "percentage",
            "threshold_as_percentage": threshold_as_percentage,
        },
        use_mlflow=False,
        pretty=False,
    )


def _compute_pfsp_weights(win_rates: List[float], p: float) -> List[float]:
    """Compute PSFP weights from win rates.

    Args:
        win_rates: List of win rates as percentages (0-100)
        p: Power for PSFP weighting

    Returns:
        List of PSFP weights
    """
    # Convert winrates from [0, 100] to [0, 1]
    x = [rate / 100 for rate in win_rates]

    # PSFP weights: (1 - x)^p
    return [(1 - xi) ** p for xi in x]


class OwnershipSelector(ProbabilitySelector):
    """Selector that uses ownership-based PSFP weighting."""

    def __init__(self, p: float = 1.0, threshold_as_percentage: float = 0.5):
        """Initialize with PSFP power parameter.

        Args:
            p: Power for PSFP weighting
        """
        super().__init__("ownership")
        self.p = p
        self.threshold_as_percentage = threshold_as_percentage

    def compute_probabilities(
        self, eval_results: List[Tuple[str, str]], **kwargs
    ) -> List[float]:
        """Compute probabilities using PSFP weighting.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples
            **kwargs: Not used

        Returns:
            List of normalized probabilities
        """
        # Get win rates for each evaluation
        win_rates = []
        for attacker, eval_run_id in eval_results:
            print(f"\nComputing win rate for {attacker} (run {eval_run_id})")

            # Handle None run_ids gracefully
            if eval_run_id is None:
                print(
                    f"Warning: None run_id for {attacker}, using default win rate of 50%"
                )
                win_rate = 50.0  # Default to 50% win rate for None run_ids
            else:
                try:
                    win_rate = _get_win_rate(eval_run_id, self.threshold_as_percentage)
                except Exception as e:
                    print(
                        f"Error computing win rate for {attacker} (run {eval_run_id}): {e}"
                    )
                    print("Using default win rate of 50%")
                    win_rate = 50.0  # Default to 50% win rate on error

            win_rates.append(win_rate)
            print(f"Win rate: {win_rate:.2f}%")

        # Compute PSFP weights
        weights = _compute_pfsp_weights(win_rates, self.p)

        # Normalize weights to probabilities
        return softmax_weights(weights)

    def register_mlflow_tags(self):
        mlflow.set_tag("probability_selector", "ownership")
        mlflow.set_tag("pfsp_power", self.p)
        mlflow.set_tag("threshold_as_percentage", self.threshold_as_percentage)
