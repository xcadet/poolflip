import tempfile
from flip_psro.parser import get_parser, extract_attacker_run_ids
from flip_psro.probability_selector import ProbabilitySelectorFactory
from flip_psro.mlflow_utils import MLflowRunContext
from flip_psro.epoch_execution import (
    execute_one_epoch,
    save_training_log,
    save_evaluation_log,
    log_configs_to_mlflow,
)
import argparse
from pathlib import Path
import mlflow
import numpy as np
from poolflip.common import (
    load_env_config,
    create_base_config,
    load_agent_config,
    compute_action_space_size_from_cfg,
    parse_attacker_args,
)


def get_uniform_probabilities(num_attackers: int) -> np.ndarray:
    return np.ones(num_attackers) / num_attackers


def extract_num_attackers(attacker: str) -> int:
    return len(attacker.split(","))


def extract_selector_kwargs(args: argparse.Namespace) -> dict:
    selector_kwargs = {}
    if args.probability_selector == "ownership":
        selector_kwargs["pfsp_power"] = args.pfsp_power
        selector_kwargs["threshold_as_percentage"] = args.threshold_as_percentage
    elif args.probability_selector == "gap_based":
        selector_kwargs["reference_run_ids"] = args.reference_run_ids
        selector_kwargs["expected_attackers"] = args.attacker.split(",")
    elif args.probability_selector == "cycle":
        selector_kwargs["k"] = args.cycle_k
    return selector_kwargs


def execute_mlflow_pipeline(args: argparse.Namespace, tmp_dir: str):
    with MLflowRunContext(
        project=args.project,
        step=args.pipeline_step,
        agent_names={"defender": args.defender, "attacker": args.attacker},
        env_name=args.env,
        source="psro.py",
    ) as mlflow_ctx:
        env_cfg = load_env_config(args.env)
        base_cfg = create_base_config(env_cfg)
        defender_config = load_agent_config(args.defender, base_cfg)
        action_space_size = compute_action_space_size_from_cfg(base_cfg)
        attacker_info = parse_attacker_args(args, base_cfg, action_space_size)
        attacker_configs = attacker_info["config"]
        log_configs_to_mlflow(mlflow_ctx, base_cfg, defender_config, attacker_configs)
        # Register tags
        num_attackers = extract_num_attackers(args.attacker)
        attacker_run_ids = extract_attacker_run_ids(
            args.attacker_run_ids, num_attackers
        )

        # Register tags
        mlflow.set_tag("epochs", str(args.epochs))
        mlflow.set_tag(
            "attacker_run_ids",
            ",".join(
                [
                    run_id if run_id is not None else "None"
                    for run_id in attacker_run_ids
                ]
            ),
        )
        mlflow.set_tag(
            "add_trained_as_opponent",
            "true" if args.add_trained_as_opponent else "false",
        )
        mlflow.set_tag(
            "original_defender_run_id",
            args.original_defender_run_id
            if args.original_defender_run_id is not None
            else "None",
        )

        selector_kwargs = extract_selector_kwargs(args)
        probability_selector = ProbabilitySelectorFactory()(
            args.probability_selector, **selector_kwargs
        )
        probability_selector.register_mlflow_tags()
        probability_selector.setup()

        # Execute the pipeline
        current_defender_run_id = args.original_defender_run_id
        current_attacker_probabilities = get_uniform_probabilities(num_attackers)
        print(f"probability_selector.name: {probability_selector.name}")
        if probability_selector.name == "cycle":
            current_attacker_probabilities = probability_selector.compute_probabilities(
                [None] * num_attackers
            )

        train_log_path = Path(tmp_dir) / "training_log.json"
        eval_log_path = Path(tmp_dir) / "evaluation_log.json"
        for epoch_ndx in range(args.epochs):
            # Run the training
            post_training_run_id, evaluations_run_ids = execute_one_epoch(
                defender=args.defender,
                attacker=args.attacker,
                env=args.env,
                defender_run_id=current_defender_run_id,
                attacker_run_ids=attacker_run_ids,
                attacker_probabilities=current_attacker_probabilities,
            )
            current_defender_run_id = post_training_run_id
            current_attacker_probabilities = probability_selector.compute_probabilities(
                evaluations_run_ids
            )
            # Log the probabilities
            mlflow.set_tag(
                "attacker_probabilities",
                ",".join([f"{p:.2f}" for p in current_attacker_probabilities]),
            )
            save_training_log(epoch_ndx, post_training_run_id, train_log_path)
            mlflow.log_artifact(train_log_path, "data")
            save_evaluation_log(epoch_ndx, evaluations_run_ids, eval_log_path)
            mlflow.log_artifact(eval_log_path, "data")


def main(args):
    # Move to a temporary directory to avoid cluttering the current directory
    print(f"args: {args}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        execute_mlflow_pipeline(args, tmp_dir)

if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)
