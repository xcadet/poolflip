"""Evaluation script for NextFlip reinforcement learning agents.

This script handles the evaluation pipeline for NextFlip agents, including:
- Configuration management
- MLflow integration
- Ray distributed evaluation
- Results logging and analysis
"""

import argparse
import json
from typing import Any, Dict, Optional, Tuple

import mlflow
import numpy as np
import ray
from omegaconf import DictConfig, OmegaConf

from poolflip.common import (
    create_base_config,
    get_base_parser,
    get_per_task_resource_config,
    load_agent_config,
    load_env_config,
    log_config_as_yaml,
)
import traceback
import sys

from flip_psro.experiment import run_experiment_with_config
from flip_psro.mlflow_utils import MLflowRunContext
from poolflip.agents import create_agent
from poolflip.poolflip import compute_action_space_size


@ray.remote(
    num_cpus=get_per_task_resource_config()[0],
    num_gpus=get_per_task_resource_config()[1],
)
def ray_wrapped_eval(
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
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Run evaluation with MLflow logging.

    Args:
        cfg_dict: Base configuration dictionary
        defender_name: Name of defender agent
        defender_config_dict: Defender configuration dictionary
        attacker_name: Name of attacker agent
        attacker_config_dict: Attacker configuration dictionary
        env_name: Name of environment configuration
        project: MLflow project name
        step: Pipeline step name
        defender_run_id: Optional MLflow run ID for defender model
        attacker_run_id: Optional MLflow run ID for attacker model

    Returns:
        Tuple of (MLflow run ID, evaluation results dictionary)
    """
    cfg = OmegaConf.create(cfg_dict)
    defender_config = OmegaConf.create(defender_config_dict)
    attacker_config = OmegaConf.create(attacker_config_dict)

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
            # Log configurations
            log_config_as_yaml(cfg, "base_config.yaml")
            log_config_as_yaml(defender_config, "defender_config.yaml")
            log_config_as_yaml(attacker_config, "attacker_config.yaml")

            # Set model paths from run IDs
            print("Setting model paths from run IDs")
            print("Defender run ID:", defender_run_id)
            print("Attacker run ID:", attacker_run_id)
            run_ids = {"defender": defender_run_id, "attacker": attacker_run_id}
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

            mlflow_ctx.log_configs(
                cfg, {"defender": defender_config, "attacker": attacker_config}
            )

            # Create and configure agents
            agents = create_evaluation_agents(
                defender_config,
                attacker_config,
                action_space_size,
                cfg.num_steps,
                cfg.env.num_resources,
            )

            # Run evaluation and process results
            results = run_evaluation(cfg, agents)

            return mlflow_ctx.run_id, results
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


def create_evaluation_agents(
    defender_config: DictConfig,
    attacker_config: DictConfig,
    action_space_size: int,
    num_steps: int,
    num_resources: int,
) -> Dict[str, Any]:
    """Create and configure agents for evaluation.

    Args:
        defender_config: Defender configuration
        attacker_config: Attacker configuration
        action_space_size: Size of action space

    Returns:
        Dictionary mapping agent roles to agent instances
    """
    defender = create_agent(
        defender_config, action_space_size, num_steps, num_resources
    )
    attacker = create_agent(
        attacker_config, action_space_size, num_steps, num_resources
    )

    # Set agents to evaluation mode
    defender.set_trainable(False)
    attacker.set_trainable(False)

    return {"defender": defender, "attacker": attacker}


def run_evaluation(
    cfg: DictConfig, agents: Dict[str, Any]
) -> Dict[str, Dict[str, float]]:
    """Run evaluation and process results.

    Args:
        cfg: Base configuration
        agents: Dictionary mapping agent roles to agent instances

    Returns:
        Dictionary containing evaluation results for each agent
    """
    # Run evaluation
    print(f"Running evaluation with agents: {agents}")
    episodes_to_agents_rewards = run_experiment_with_config(cfg, agents)

    # Calculate statistics for each agent
    results = {}
    for agent_name in agents.keys():
        rewards = [
            episodes_to_agents_rewards[episode][agent_name]
            for episode in episodes_to_agents_rewards
            if agent_name in episodes_to_agents_rewards[episode]
        ]
        avg_reward = np.mean(rewards)
        std_reward = np.std(rewards)

        # Log metrics to MLflow
        mlflow.log_metric(f"{agent_name}_avg_reward", avg_reward)
        mlflow.log_metric(f"{agent_name}_std_reward", std_reward)

        # Store results
        results[agent_name] = {
            "avg_reward": avg_reward.item(),
            "std_reward": std_reward.item(),
        }

    return results


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed command line arguments
    """
    parser = get_base_parser(
        default_env="episodes=1k_steps=100_players=2_resources=1", default_step="eval"
    )
    parser.description = "Evaluate agents with MLflow integration"
    return parser.parse_args()


def main() -> str:
    """Main evaluation script entry point.

    Returns:
        str: The MLflow run ID for the evaluation run
    """
    args = parse_args()
    print(args)

    # Load configurations
    env_cfg = load_env_config(args.env)
    base_cfg = create_base_config(env_cfg)

    print(args)

    defender_config = load_agent_config(args.defender, base_cfg)
    attacker_config = load_agent_config(args.attacker, base_cfg)

    # Initialize Ray
    ray.init(address="auto", ignore_reinit_error=True)

    # Run evaluation
    task = ray_wrapped_eval.remote(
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

    run_id, results = ray.get(task)
    print(f"Evaluation completed. Run ID: {run_id}")
    print("Results:", json.dumps(results, indent=2))

    return run_id


if __name__ == "__main__":
    main()
