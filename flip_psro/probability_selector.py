from flip_psro.selectors.ProbabilitySelector import ProbabilitySelector
from flip_psro.selectors.UniformSelector import UniformSelector
from flip_psro.selectors.OwnershipSelector import OwnershipSelector
from flip_psro.selectors.GapBasedSelector import GapBasedSelector
from flip_psro.selectors.IBR import IBRSelector


class ProbabilitySelectorFactory:
    def __init__(self):
        pass

    def __call__(self, selector_type: str, **kwargs) -> ProbabilitySelector:  # type: ignore
        """Factory function to create probability selectors.

        Args:
            selector_type: Type of selector to create
            **kwargs: Additional arguments for the selector

        Returns:
            Configured probability selector instance

        Raises:
            ValueError: If selector_type is invalid
        """
        if selector_type == "uniform":
            return UniformSelector()
        elif selector_type == "ownership":
            if "pfsp_power" not in kwargs:
                raise ValueError("pfsp_power is required for ownership selector")
            if "threshold_as_percentage" not in kwargs:
                raise ValueError(
                    "threshold_as_percentage is required for ownership selector"
                )
            return OwnershipSelector(
                p=kwargs["pfsp_power"],
                threshold_as_percentage=kwargs["threshold_as_percentage"],
            )
        elif selector_type == "gap_based":
            if "reference_run_ids" not in kwargs:
                raise ValueError("reference_run_ids is required for gap-based selector")
            if "expected_attackers" not in kwargs:
                raise ValueError(
                    "expected_attackers is required for gap-based selector"
                )
            return GapBasedSelector(
                reference_run_ids=kwargs["reference_run_ids"],
                expected_attackers=kwargs["expected_attackers"],
            )
        elif selector_type == "cycle":
            if "k" not in kwargs:
                raise ValueError("k is required for cycle selector")
            return IBRSelector(k=kwargs["k"])
        else:
            raise ValueError(f"Unknown probability selector type: {selector_type}")
