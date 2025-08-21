import argparse
from poolflip.common import get_base_parser, experiment_id_type
from typing import List

_DEFAULT_ITERATIONS = 10
_DEFAULT_PSFP_POWER = 1.0
_DEFAULT_THRESHOLD = 0.5
_DEFAULT_ENV = "episodes=1k_steps=100_players=2_resources=1"
_DEFAULT_STEP = "psro"


def add_ownership_group(parser: argparse.ArgumentParser) -> None:
    """Add parsing information for the ownership-based probability selection"""
    ownership_group = parser.add_argument_group(
        "Ownership-based probability selection arguments"
    )
    ownership_group.add_argument(
        "--pfsp_power",
        type=float,
        default=_DEFAULT_PSFP_POWER,
        help="Power p for PFSP weighting when using ownership selector",
    )
    ownership_group.add_argument(
        "--threshold_as_percentage",
        type=float,
        default=_DEFAULT_THRESHOLD,
        help="Threshold for ownership-based probability selection",
    )


def add_gap_group(parser: argparse.ArgumentParser) -> None:
    """Add parsing information for the gap-based probability selection"""
    gap_group = parser.add_argument_group("Gap-based probability selection arguments")
    gap_group.add_argument(
        "--reference_run_ids",
        type=experiment_id_type,
        action="append",
        help="List of reference run IDs for gap-based probability selection. Can be raw run IDs or named experiments in format 'name:<name>'. Can be specified multiple times.",
    )


def get_parser(
    default_env: str = _DEFAULT_ENV, default_step: str = _DEFAULT_STEP
) -> argparse.ArgumentParser:
    """Get the parser for the PSRO chain training.

    Args:
        default_env: The default environment to use
        default_step: The default step to use
    Returns:
        The parser for the PSRO chain training
    """
    parser = get_base_parser(
        default_env=default_env,
        default_step=default_step,
    )
    parser.add_argument(
        "--epochs", type=int, default=_DEFAULT_ITERATIONS, help="Number of PSRO epochs"
    )
    parser.add_argument(
        "--probability_selector",
        type=str,
        default="uniform",
        choices=["uniform", "ownership", "gap_based", "cycle"],
        help="Selection method for the probability selector",
    )
    parser.add_argument(
        "--attacker_run_ids",
        type=experiment_id_type,
        action="append",
        help="List of run IDs for PPO attackers. Can be raw run IDs or named experiments in format 'name:<name>'. Can be specified multiple times with the flag or as a comma-separated list. Must match the number of PPO attackers specified.",
    )
    parser.add_argument(
        "--add_trained_as_opponent",
        action="store_true",
        help="If set, adds the newly trained model as an opponent in subsequent iterations",
    )
    parser.add_argument(
        "--original_defender_run_id",
        type=experiment_id_type,
        help="Run ID of the original defender model",
    )
    add_ownership_group(parser)
    add_gap_group(parser)
    add_cycle_group(parser)
    return parser


def add_cycle_group(parser: argparse.ArgumentParser) -> None:
    """Add parsing information for the cycle probability selection"""
    cycle_group = parser.add_argument_group("Cycle probability selection arguments")
    cycle_group.add_argument(
        "--cycle_k", type=int, default=1, help="Number of attackers to cycle through"
    )


def extract_attacker_run_ids(
    raw_attacker_run_ids: str | None, num_attackers: int
) -> List[str]:
    attacker_run_ids = []
    # If there are multiple run IDs and they are comma separated then we need to split them
    if raw_attacker_run_ids is None:
        # If there no attacker ids, then we need to create a list of None values
        attacker_run_ids.extend([None] * num_attackers)
    else:
        # If there is only one run ID, then we need to split it by comma
        attacker_run_ids.extend(
            [rid.strip() for rid in raw_attacker_run_ids.split(",")]
        )
    assert (
        len(attacker_run_ids) == num_attackers
    ), f"Number of attacker run IDs must match the number of attackers. Got {len(attacker_run_ids)} but expected {num_attackers}"
    return attacker_run_ids