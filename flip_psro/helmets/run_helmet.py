#!/usr/bin/env python3
import argparse
import json

from mlflow.tracking import MlflowClient
from typing import Any

from poolflip.common import experiment_id_type
from flip_psro.helmets.CheckpointHelmet import CheckpointHelmet
from flip_psro.helmets.ConfigHelmet import ConfigHelmet
from flip_psro.helmets.MetricsHelmet import MetricsHelmet
from flip_psro.helmets.Helmet import Helmet
from flip_psro.helmets.PlotRewardsHelmet import PlotRewardsHelmet
from flip_psro.helmets.RewardHelmet import (
    AttackerRewardTableHelmet,
    DefenderRewardTableHelmet,
)
from flip_psro.helmets.OwnershipHelmet import (
    AttackerOwnershipTableHelmet,
    DefenderOwnershipTableHelmet,
)
from flip_psro.helmets.WinRateByOwnershipHelmet import (
    AttackerWinRateByOwnershipHelmet,
    DefenderWinRateByOwnershipHelmet,
)
from flip_psro.helmets.WinRateHelmet import (
    AttackerWinRateByRewardHelmet,
    DefenderWinRateByRewardHelmet,
    WinRatesByRewardHelmet,
)


def get_experiment_id(run_id: str) -> str:
    """Get the experiment ID for a given run ID.

    Args:
        run_id: The MLflow run ID

    Returns:
        The experiment ID that contains this run
    """
    client = MlflowClient()
    run = client.get_run(run_id)
    return run.info.experiment_id


class HelmetFactory:
    """Factory class for creating helmet instances."""

    def __init__(self, experiment_id: str, run_id: str):
        self.experiment_id = experiment_id
        self.run_id = run_id

    def get_helmet(self, helmet_name: str, **kwargs) -> Helmet:
        """Create a helmet instance by name.

        Args:
            helmet_name: Name of the helmet to create
            **kwargs: Additional arguments to pass to the helmet constructor

        Returns:
            A helmet instance
        """
        helmet_map = {
            "metrics": MetricsHelmet,
            "config": ConfigHelmet,
            "checkpoint": CheckpointHelmet,
            "defender_rewards": DefenderRewardTableHelmet,
            "attacker_rewards": AttackerRewardTableHelmet,
            "win_rates_by_rewards": WinRatesByRewardHelmet,
            "plot_rewards": PlotRewardsHelmet,
            "defender_ownership": DefenderOwnershipTableHelmet,
            "attacker_ownership": AttackerOwnershipTableHelmet,
            "defender_win_rate_by_rewards": DefenderWinRateByRewardHelmet,
            "attacker_win_rate_by_rewards": AttackerWinRateByRewardHelmet,
            "defender_win_rate_by_ownership": DefenderWinRateByOwnershipHelmet,
            "attacker_win_rate_by_ownership": AttackerWinRateByOwnershipHelmet,
        }

        if helmet_name not in helmet_map:
            raise ValueError(
                f"Unknown helmet: {helmet_name}. "
                f"Available helmets: {', '.join(helmet_map.keys())}"
            )

        return helmet_map[helmet_name](self.experiment_id, self.run_id, **kwargs)


def run_helmet(
    run_id: str,
    helmet_name: str,
    helmet_args: dict[str, Any] = None,
    use_mlflow: bool = True,
    pretty: bool = False,
) -> dict:
    try:
        experiment_id = get_experiment_id(run_id)

        # Parse and normalize arguments
        helmet_kwargs = helmet_args or {}

        # Create and run helmet
        helmet_factory = HelmetFactory(experiment_id, run_id)
        helmet = helmet_factory.get_helmet(helmet_name, **helmet_kwargs)

        results = helmet.execute() if use_mlflow else helmet.process()

        # Optional pretty printing
        if pretty:
            print("\nResults for run", run_id)
            print("=" * 50)
            if isinstance(results, dict):
                for key, value in results.items():
                    print(f"\n{key.upper()}:")
                    print("-" * 30)
                    if isinstance(value, dict):
                        for subkey, subvalue in value.items():
                            print(f"{subkey}: {subvalue}")
                    else:
                        print(value)
            else:
                print(results)
        else:
            print(json.dumps(results, indent=2))

        return results

    except Exception as e:
        print(f"Error processing run {run_id}: {str(e)}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Run a helmet processor on a specific MLflow run"
    )
    parser.add_argument(
        "run_id", type=experiment_id_type, help="The MLflow run ID to process"
    )
    parser.add_argument(
        "helmet_name",
        help="The helmet to process (metrics, config, checkpoint, defender_reward, or attacker_reward)",
    )
    parser.add_argument(
        "--pretty", action="store_true", help="Pretty print the results"
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Skip MLflow logging and just return results",
    )
    parser.add_argument(
        "helmet_args",
        nargs="*",
        help="Additional arguments to pass to the helmet",
        metavar="HELMET_ARG",
    )

    args = parser.parse_args()

    # Convert CLI key=value args into dict
    parsed_args = {}
    for arg in args.helmet_args:
        if "=" in arg:
            key, value = arg.split("=", 1)
            parsed_args[key] = value
        else:
            parsed_args[arg] = True

    run_helmet(
        run_id=args.run_id,
        helmet_name=args.helmet_name,
        helmet_args=parsed_args,
        use_mlflow=not args.no_mlflow,
        pretty=args.pretty,
    )


if __name__ == "__main__":
    main()
