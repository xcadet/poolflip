"""Training script for PoolFlip reinforcement learning agents.

This script handles the training pipeline for PoolFlip agents, including:
- Configuration management
- MLflow integration
- Ray distributed training
- Early stopping
"""

import argparse
import sys
import traceback
from pathlib import Path
from typing import Dict, Optional

import mlflow
import ray
from omegaconf import DictConfig, OmegaConf
import os

from poolflip.common import (
    check_mlflow_connection,
    create_base_config,
    get_base_parser,
    load_agent_config,
    load_env_config,
    log_config_as_yaml,
    compute_action_space_size_from_cfg,
    get_per_task_resource_config,
    parse_attacker_args,
)
from flip_psro.mlflow_utils import MLflowRunContext
from poolflip.poolflip import compute_action_space_size
from flip_psro.train_script_core import run_training_job


@ray.remote(
    num_cpus=get_per_task_resource_config()[0],
    num_gpus=get_per_task_resource_config()[1],
)
def ray_wrapped_train(
    cfg_dict: Dict,
    defender_name: str,
    defender_config_dict: Dict,
    attacker_name: str,
    attacker_config_dict: Dict,
    env_name: str,
    project: str,
    step: str,
    defender_run_id: Optional[str] = None,
    attacker_run_id: Optional[str] = None,
) -> str:
    """Ray-wrapped training function for distributed execution.

    Args:
        cfg_dict: Base configuration dictionary
        defender_name: Name of defender agent
        defender_config_dict: Defender configuration dictionary
        attacker_name: Name of attacker agent
        attacker_config_dict: Attacker configuration dictionary
        env_name: Environment name
        project: MLflow project name
        step: Pipeline step name
        defender_run_id: Optional MLflow run ID for defender model
        attacker_run_id: Optional MLflow run ID for attacker model

    Returns:
        MLflow run ID for the training run

    Raises:
        Exception: If training fails
    """

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(tracking_uri)
    check_mlflow_connection()
    mlflow.set_experiment(project)

    experiment = mlflow.get_experiment_by_name(project)
    print(
        f"[MLflow] Using experiment '{experiment.name}' "
        f"(ID: {experiment.experiment_id})"
    )

    with MLflowRunContext(
        project=project,
        step=step,
        agent_names={"defender": defender_name, "attacker": attacker_name},
        env_name=env_name,
    ) as mlflow_ctx:
        # Set run IDs as tags
        mlflow.set_tag("defender_run_id", defender_run_id)
        mlflow.set_tag("attacker_run_id", attacker_run_id)

        try:
            cfg = OmegaConf.create(cfg_dict)
            defender_config = OmegaConf.create(defender_config_dict)
            attacker_config = OmegaConf.create(attacker_config_dict)

            # Log configurations
            log_config_as_yaml(cfg, "base_config.yaml")
            log_config_as_yaml(defender_config, "defender_config.yaml")
            log_config_as_yaml(attacker_config, "attacker_config.yaml")

            # Set model paths from run IDs
            print("Setting model paths from run IDs")
            print("Defender run ID:", defender_run_id)
            print("Attacker run ID:", attacker_run_id)

            # Handle attacker run IDs that might be a list
            attacker_run_ids = attacker_run_id
            if isinstance(attacker_run_id, str) and "," in attacker_run_id:
                attacker_run_ids = [rid.strip() for rid in attacker_run_id.split(",")]
                # Convert "None" to None
                attacker_run_ids = [
                    None if rid.lower() == "none" else rid for rid in attacker_run_ids
                ]

            run_ids = {"defender": defender_run_id, "attacker": attacker_run_ids}
            print(f"Run IDs: {run_ids}")
            model_paths = mlflow_ctx.set_model_paths(run_ids)
            if model_paths:
                defender_config.checkpoint_path = model_paths["defender"]
                attacker_config.checkpoint_path = model_paths["attacker"]

            # Compute action space size
            action_space_size = compute_action_space_size(
                cfg.env.num_resources,
                cfg.env.num_global_actions,
                len(cfg.env.actions_to_costs),
            )
            print("-" * 100)
            print("attacker_config", attacker_config)
            print("-" * 100)
            print("defender_config", defender_config)
            print("-" * 100)
            mlflow_ctx.log_configs(
                cfg, {"defender": defender_config, "attacker": attacker_config}
            )

            run_training_job(cfg, defender_config, attacker_config, action_space_size)

            return mlflow_ctx.run_id

        except Exception as e:
            error_msg = traceback.format_exc()
            mlflow.log_param("error_type", type(e).__name__)
            mlflow.log_param("error_message", str(e))
            mlflow.log_text(error_msg, "error_log.txt")

            client = mlflow.tracking.MlflowClient()
            client.set_terminated(mlflow_ctx.run_id, status="FAILED")

            print(
                f"[ERROR] Training failed for run ID {mlflow_ctx.run_id}:\n{error_msg}",
                file=sys.stderr,
            )
            raise


def load_early_stopping_config() -> DictConfig:
    """Load early stopping configuration from file.

    Returns:
        DictConfig containing early stopping parameters

    Raises:
        ValueError: If configuration file not found
    """
    config_path = Path("config/early_stopping.yaml")
    if not config_path.exists():
        raise ValueError("Early stopping configuration file not found")
    return OmegaConf.load(config_path)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed command line arguments
    """
    parser = get_base_parser()
    parser.add_argument(
        "--early_stopping", type=bool, help="Override early stopping enabled flag"
    )
    parser.add_argument("--patience", type=int, help="Override early stopping patience")
    parser.add_argument(
        "--min_delta", type=float, help="Override early stopping min delta"
    )
    parser.add_argument(
        "--window_size", type=int, help="Override early stopping window size"
    )
    return parser.parse_args()


def main() -> str:
    """Main training script entry point.

    Returns:
        str: The MLflow run ID for the training run
    """
    args = parse_args()

    env_cfg = load_env_config(args.env)
    early_stopping_cfg = load_early_stopping_config()
    base_cfg = create_base_config(env_cfg, early_stopping_cfg, args)

    # Load defender configuration
    defender_config = load_agent_config(args.defender, base_cfg)

    # Parse attacker arguments and create attacker agent(s)
    action_space_size = compute_action_space_size_from_cfg(base_cfg)
    print(args, base_cfg, action_space_size)
    attacker_info = parse_attacker_args(args, base_cfg, action_space_size)
    attacker_config = attacker_info["config"]

    ray.init(address="auto", ignore_reinit_error=True)
    task = ray_wrapped_train.remote(
        OmegaConf.to_container(base_cfg, resolve=True),
        args.defender,
        OmegaConf.to_container(defender_config, resolve=True),
        args.attacker,
        OmegaConf.to_container(attacker_config, resolve=True),
        args.env,
        args.project,
        args.pipeline_step,
        args.defender_run_id,
        args.attacker_run_id,
    )
    run_id = ray.get(task)
    print(f"Training completed. Run ID: {run_id}")
    return run_id


if __name__ == "__main__":
    main()
