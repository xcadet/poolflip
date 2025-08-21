from typing import List, Tuple
from flip_psro.selectors.ProbabilitySelector import ProbabilitySelector
import mlflow
from flip_psro.helmets.run_helmet import run_helmet
from flip_psro.selectors.common import softmax_weights


def _get_mean_reward(run_id: str) -> float:
    """Get mean reward for a run.

    Args:
        run_id: MLflow run ID

    Returns:
        Mean reward value
    """
    results = run_helmet(
        run_id=run_id,
        helmet_name="defender_rewards",
        helmet_args={"output_format": "mean"},
        use_mlflow=False,
        pretty=False,
    )
    return results


def _get_attacker_from_run(run_id: str) -> str:
    """Get attacker type from run ID by checking MLflow tags.

    Args:
        run_id: MLflow run ID

    Returns:
        Attacker type from run tags
    """
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    if "attacker" not in run.data.tags:
        raise ValueError(f"Run {run_id} does not have attacker tag")
    return run.data.tags["attacker"]


class GapBasedSelector(ProbabilitySelector):
    """Selector that uses performance ratios for weighting."""

    def __init__(self, reference_run_ids: List[str], expected_attackers: List[str]):
        """Initialize with reference run IDs.

        Args:
            reference_run_ids: List of reference run IDs for each attacker
            expected_attackers: List of attacker types in the order they should be matched
        """
        super().__init__("gap_based")
        self.expected_attackers = expected_attackers
        self.reference_run_ids = self._order_reference_runs(reference_run_ids)
        print(
            "Created GapBasedSelector with reference run IDs: ", self.reference_run_ids
        )
        self.reference_performances = None
        self.reference_attackers = None

    def _order_reference_runs(self, reference_run_ids: List[str]) -> List[str]:
        """Order reference run IDs to match expected attacker order.

        Args:
            reference_run_ids: List of reference run IDs

        Returns:
            Ordered list of reference run IDs matching expected attacker order

        Raises:
            ValueError: If reference runs don't contain all expected attackers
        """
        # Get attacker for each run ID
        run_to_attacker = {}
        for run_id in reference_run_ids:
            attacker = _get_attacker_from_run(run_id)
            run_to_attacker[run_id] = attacker

        # Check if we have all expected attackers
        found_attackers = set(run_to_attacker.values())
        missing_attackers = set(self.expected_attackers) - found_attackers
        if missing_attackers:
            raise ValueError(
                f"Missing reference runs for attackers: {missing_attackers}"
            )

        # Create mapping from attacker to run ID
        attacker_to_run = {v: k for k, v in run_to_attacker.items()}

        # Order run IDs according to expected attacker order
        ordered_runs = []
        for attacker in self.expected_attackers:
            if attacker not in attacker_to_run:
                raise ValueError(f"No reference run found for attacker: {attacker}")
            ordered_runs.append(attacker_to_run[attacker])

        return ordered_runs

    def _validate_reference_runs(self, attackers: List[str]):
        """Validate that reference runs match the expected attackers.

        Args:
            attackers: List of attacker types to validate against

        Raises:
            ValueError: If reference runs don't match expected attackers
        """
        if self.reference_attackers is None:
            self.reference_attackers = []
            for run_id in self.reference_run_ids:
                attacker = _get_attacker_from_run(run_id)
                self.reference_attackers.append(attacker)

        # Check if we have the right number of reference runs
        if len(self.reference_attackers) != len(attackers):
            raise ValueError(
                f"Number of reference runs ({len(self.reference_attackers)}) "
                f"does not match number of attackers ({len(attackers)})"
            )

        # Check if attackers match
        for ref_attacker, expected_attacker in zip(self.reference_attackers, attackers):
            if ref_attacker != expected_attacker:
                raise ValueError(
                    f"Reference run attacker ({ref_attacker}) does not match "
                    f"expected attacker ({expected_attacker})"
                )

    def _compute_reference_performances(self):
        """Compute and cache reference performances if not already computed."""
        if self.reference_performances is not None:
            return

        print("\nComputing reference performances...")
        self.reference_performances = []

        # Print table header
        print("\nReference Performance Results:")
        print("-" * 80)
        print(f"{'Attacker Type':<30} {'Run ID':<40} {'Mean Reward':>10}")
        print("-" * 80)

        for ref_run_id in self.reference_run_ids:
            ref_perf = _get_mean_reward(ref_run_id)
            self.reference_performances.append(ref_perf)

            # Get attacker type from run tags
            attacker_type = _get_attacker_from_run(ref_run_id)
            print(f"{attacker_type:<30} {ref_run_id:<40} {ref_perf:>10.2f}")

        print("-" * 80)
        print(
            f"{'Average Reference Performance':<70} {sum(self.reference_performances)/len(self.reference_performances):>10.2f}"
        )
        print("-" * 80)

    def _compute_performance_gaps(
        self, eval_results: List[Tuple[str, str]]
    ) -> List[float]:
        """Compute performance gaps between reference and current runs.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples

        Returns:
            List of gaps (reference - current), higher means worse current performance
        """
        gaps = []
        print("\nCurrent vs Reference Performance (Gap-Based):")
        print("-" * 100)
        print(f"{'Attacker Type':<30} {'Current':>10} {'Reference':>10} {'Gap':>10}")
        print("-" * 100)

        for (attacker, eval_run_id), ref_perf in zip(
            eval_results, self.reference_performances
        ):
            # Handle None run_ids gracefully
            if eval_run_id is None:
                print(
                    f"Warning: None run_id for {attacker}, using default performance of 0.0"
                )
                current_perf = 0.0  # Default to 0.0 performance for None run_ids
            else:
                try:
                    current_perf = _get_mean_reward(eval_run_id)
                except Exception as e:
                    print(
                        f"Error computing mean reward for {attacker} (run {eval_run_id}): {e}"
                    )
                    print("Using default performance of 0.0")
                    current_perf = 0.0  # Default to 0.0 performance on error

            gap = max(ref_perf - current_perf, 0.0)
            gaps.append(gap)

            print(
                f"{attacker:<30} {current_perf:>10.2f} {ref_perf:>10.2f} {gap:>10.2f}"
            )

        print("-" * 100)
        return gaps

    def compute_probabilities(
        self, eval_results: List[Tuple[str, str]], **kwargs
    ) -> List[float]:
        """Compute probabilities using performance gaps.

        Args:
            eval_results: List of (attacker_type, eval_run_id) tuples

        Returns:
            List of normalized probabilities
        """
        # Validate reference runs
        attackers = [a for a, _ in eval_results]
        self._validate_reference_runs(attackers)

        # Ensure reference performances are cached
        self._compute_reference_performances()

        # Compute gaps (reference - current)
        gaps = self._compute_performance_gaps(eval_results)

        # Normalize gaps to probabilities (ensure all ≥ 0)
        min_gap = min(gaps)
        max_gap = max(gaps)

        if max_gap == min_gap:
            # All gaps are the same: uniform probability
            weights = [1.0 for _ in gaps]
        else:
            weights = [(gap - min_gap) / (max_gap - min_gap) for gap in gaps]

        return softmax_weights(weights)

    def register_mlflow_tags(self) -> None:
        super().register_mlflow_tags()
        mlflow.set_tag("reference_run_ids", ",".join(self.reference_run_ids))
        mlflow.set_tag("expected_attackers", ",".join(self.expected_attackers))

    def setup(self) -> None:
        self._compute_reference_performances()
