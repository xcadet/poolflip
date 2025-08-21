"""Common functionality shared between training and evaluation scripts.

This module contains shared functionality used by both training and evaluation scripts,
including:
- Configuration management
- MLflow integration
- Ray distributed execution
- Common utilities
"""

import argparse
import multiprocessing
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from poolflip.agents import create_agent
from poolflip.agents.PoolRandomAgent import PoolRandomAgent
from poolflip.poolflip import compute_action_space_size
from poolflip.utils import DEFAULT_ACTIONS_TO_COSTS


def compute_action_space_size_from_cfg(cfg: DictConfig) -> int:
    """Compute action space size from configuration.

    Args:
        cfg: Configuration containing environment parameters

    Returns:
        int: Size of the action space
    """
    return compute_action_space_size(
        cfg.env.num_resources,
        cfg.env.num_global_actions,
        len(cfg.env.actions_to_costs),
    )


def log_config_as_yaml(
    config: DictConfig, filename: str, artifact_path: str = "configs"
) -> None:
    """Save a Hydra/OmegaConf config as a YAML artifact in MLflow.

    Args:
        config: OmegaConf object to save
        filename: The desired file name (e.g. "defender_config.yaml")
        artifact_path: Folder in MLflow to place it under
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        file = os.path.join(tmp_dir, filename)
        with open(file, "w", encoding="utf-8") as f:
            yaml.dump(OmegaConf.to_container(config, resolve=True), f)
        mlflow.log_artifact(file, artifact_path=artifact_path)


def check_mlflow_connection() -> None:
    """Verify connection to MLflow tracking server.

    Raises:
        RuntimeError: If connection to MLflow server fails
    """
    try:
        client = mlflow.tracking.MlflowClient()
        _ = client.search_experiments()
    except Exception as e:
        raise RuntimeError(f"Failed to connect to MLflow tracking server: {e}")


def get_num_cpus_and_gpus() -> Tuple[int, int]:
    """Get number of available CPUs and GPUs.

    Returns:
        Tuple of (num_cpus, num_gpus)
    """
    return multiprocessing.cpu_count(), torch.cuda.device_count()


def get_per_task_resource_config(gpus_per_task: int = 1) -> Tuple[int, int]:
    """Calculate resource allocation per training task.

    Args:
        gpus_per_task: Number of GPUs to allocate per task

    Returns:
        Tuple of (cpus_per_task, gpus_per_task)
    """
    num_cpus, num_gpus = get_num_cpus_and_gpus()
    num_gpus_groups = max(1, num_gpus // gpus_per_task)
    max(1, num_cpus // num_gpus_groups)
    # return num_cpus_per_task, gpus_per_task
    return 1, 0


def load_env_config(env_name: str) -> DictConfig:
    """Load environment configuration from file.

    Args:
        env_name: Name of environment configuration

    Returns:
        DictConfig containing environment configuration

    Raises:
        ValueError: If configuration file not found
    """
    config_path = Path(f"config/envs/{env_name}.yaml")
    if not config_path.exists():
        raise ValueError(f"No configuration found for environment: {env_name}")
    env_cfg = OmegaConf.load(config_path)
    if "actions_to_costs" not in env_cfg:

        env_cfg.actions_to_costs = DEFAULT_ACTIONS_TO_COSTS
    return env_cfg


def load_agent_config(agent_type: str, base_cfg: DictConfig) -> DictConfig:
    """Load agent configuration from file.

    Args:
        agent_type: Type of agent (e.g. "ppo", "sleep")
        base_cfg: Base configuration containing environment settings

    Returns:
        DictConfig containing agent configuration

    Raises:
        ValueError: If configuration file not found
    """
    config_path = Path(f"config/agents/{agent_type}.yaml")
    if not config_path.exists():
        raise ValueError(f"No configuration found for agent type: {agent_type}")
    agent_cfg = OmegaConf.load(config_path)
    agent_cfg.num_resources = base_cfg.env.num_resources
    agent_cfg.num_agents = base_cfg.env.num_players
    return agent_cfg


def create_base_config(
    env_cfg: DictConfig,
    early_stopping_cfg: Optional[DictConfig] = None,
    args: Optional[argparse.Namespace] = None,
) -> DictConfig:
    """Create base configuration from environment and early stopping configs.

    Args:
        env_cfg: Environment configuration
        early_stopping_cfg: Optional early stopping configuration
        args: Optional command line arguments

    Returns:
        DictConfig containing base configuration
    """
    base_cfg = DictConfig(
        {
            "env": {
                "max_num_steps": env_cfg.max_num_steps,
                "num_players": env_cfg.num_players,
                "num_resources": env_cfg.num_resources,
                "num_global_actions": env_cfg.num_global_actions,
                "actions_to_costs": env_cfg.actions_to_costs,
            },
            "num_episodes": env_cfg.num_episodes,
            "num_steps": env_cfg.num_steps,
            "save_every_k_episodes": env_cfg.save_every_k_episodes,
            "experiment_dir": "outputs/train",
            "early_stopping": {
                "enabled": False,
            },
        }
    )

    # Add early stopping configuration if provided
    if early_stopping_cfg and args:
        base_cfg.early_stopping = {
            "enabled": (
                args.early_stopping
                if args.early_stopping is not None
                else early_stopping_cfg.early_stopping.enabled
            ),
            "patience": (
                args.patience
                if args.patience is not None
                else early_stopping_cfg.early_stopping.patience
            ),
            "min_delta": (
                args.min_delta
                if args.min_delta is not None
                else early_stopping_cfg.early_stopping.min_delta
            ),
            "window_size": (
                args.window_size
                if args.window_size is not None
                else early_stopping_cfg.early_stopping.window_size
            ),
        }

    return base_cfg


def parse_attacker_list(attacker_str: str) -> List[str]:
    """Parse comma-separated string of attacker types into a list.

    Args:
        attacker_str: Comma-separated string of attacker types

    Returns:
        List of attacker types
    """
    return [a.strip() for a in attacker_str.split(",")]


def parse_attacker_probabilities(
    probability_str: Optional[str], num_attackers: int
) -> List[float]:
    """Parse attacker probabilities from comma-separated string.

    Args:
        probability_str: Comma-separated string of probabilities
        num_attackers: Number of attacker types

    Returns:
        List of probabilities with exactly 2 decimal places

    Raises:
        ValueError: If probabilities are invalid or don't sum to 1.00
    """
    if not probability_str:
        # For equal probabilities, ensure they sum to 1.00
        probabilities = np.full(num_attackers, 1.00 / num_attackers)
        # Need to round to 2 decimal places
        probabilities = np.round(probabilities, 2)
        # Check if sum is exactly 1.00
        if np.sum(probabilities) != 1.00:
            # Correct the probabilities to sum to 1.00
            probabilities = probabilities / np.sum(probabilities)
        return probabilities.tolist()

    try:
        probabilities = [float(p.strip()) for p in probability_str.split(",")]
    except ValueError:
        raise ValueError("All probabilities must be valid numbers")

    if len(probabilities) != num_attackers:
        raise ValueError(
            f"Number of probabilities ({len(probabilities)}) must match "
            f"number of attackers ({num_attackers})"
        )

    # Round to 2 decimal places
    probabilities = [round(p, 2) for p in probabilities]

    # Check if any probability has more than 2 decimal places
    if any(p != round(p, 2) for p in probabilities):
        raise ValueError("All probabilities must have at most 2 decimal places")

    # Need to correct the probabilities to sum to 1.00
    probabilities = probabilities / np.sum(probabilities)
    print("[DEBUG] Output of Probabilities: ", probabilities)

    return probabilities


def parse_attacker_run_ids(
    run_id_str: Optional[str], num_attackers: int
) -> Optional[List[str]]:
    """Parse attacker run IDs from comma-separated string.

    Args:
        run_id_str: Comma-separated string of run IDs
        num_attackers: Number of attacker types

    Returns:
        List of run IDs or None if no run IDs provided

    Raises:
        ValueError: If number of run IDs doesn't match number of attackers
    """
    if not run_id_str:
        return None

    # Parse the run IDs using parse_run_id_string
    resolved_ids = parse_run_id_string(run_id_str)

    # Handle the case where we get a single string back
    if isinstance(resolved_ids, str):
        resolved_ids = [resolved_ids]

    if len(resolved_ids) != num_attackers:
        raise ValueError(
            f"Number of run IDs ({len(resolved_ids)}) must match "
            f"number of attackers ({num_attackers})"
        )

    return resolved_ids


def create_attacker_pool(
    attacker_configs: List[DictConfig],
    action_space_size: int,
    num_resources: int,
    probabilities: Optional[List[float]] = None,
) -> Tuple[Any, DictConfig]:
    """Create a pool of attacker agents.

    Args:
        attacker_configs: List of attacker configurations
        action_space_size: Size of the action space
        probabilities: Optional list of probabilities for each attacker

    Returns:
        Tuple of (agent, config) where:
        - agent is either a single agent or a PoolRandomAgent
        - config is a DictConfig containing the agent configuration(s)
    """
    # Create individual agents
    agents = [
        create_agent(config, action_space_size, num_resources)
        for config in attacker_configs
    ]

    # Create pool configuration
    if len(agents) == 1:
        return agents[0], attacker_configs[0]
    else:
        # Create a nested configuration for the pool
        pool_config = DictConfig(
            {
                "type": "PoolRandomAgent",
                "probabilities": probabilities,
                "agents": {
                    f"agent_{i}": config for i, config in enumerate(attacker_configs)
                },
            }
        )
        return PoolRandomAgent(agents, probabilities), pool_config


def parse_attacker_args(
    args: argparse.Namespace,
    base_cfg: DictConfig,
    action_space_size: int,
) -> Dict[str, Union[List[str], List[float], Any, DictConfig]]:
    """Parse attacker-related command line arguments and create attacker agent(s).

    Args:
        args: Command line arguments
        base_cfg: Base configuration containing environment settings
        action_space_size: Size of the action space

    Returns:
        Dictionary containing:
        - attackers: Sorted list of attacker types
        - probabilities: List of probabilities aligned with sorted attackers
        - run_ids: Optional list of run IDs aligned with sorted attackers
        - agent: Created attacker agent or pool of agents
        - config: Configuration for the agent or pool

    Raises:
        ValueError: If arguments are invalid
    """
    # Parse all inputs in original order
    attackers = parse_attacker_list(args.attacker)
    probabilities = parse_attacker_probabilities(
        args.attacker_probabilities, len(attackers)
    )
    if isinstance(probabilities, np.ndarray):
        probabilities = probabilities.tolist()

    # Get sort order using numpy
    sort_idx = np.argsort(attackers)

    # Apply sort order to all lists
    sorted_attackers = [attackers[i] for i in sort_idx]
    sorted_probabilities = [probabilities[i] for i in sort_idx]

    # Handle run IDs - they should already be parsed by experiment_id_type
    run_ids = args.attacker_run_id
    if run_ids is not None:
        # Convert single run ID to list if needed
        if isinstance(run_ids, str):
            run_ids = [run_ids]
        # Sort run IDs to match sorted attackers
        sorted_run_ids = [run_ids[i] for i in sort_idx]
    else:
        sorted_run_ids = None

    # Load configurations for each attacker
    attacker_configs = []
    for i, attacker in enumerate(sorted_attackers):
        try:
            config = load_agent_config(attacker, base_cfg)
            # Add checkpoint path if available
            if sorted_run_ids and sorted_run_ids[i] is not None:
                # Get MLflow run and construct artifact path
                run = mlflow.get_run(sorted_run_ids[i])
                config.checkpoint_path = (
                    run.info.artifact_uri + "/checkpoints/defender_final_policy.pth"
                )
            attacker_configs.append(config)
        except ValueError as e:
            raise ValueError(
                f"Failed to load configuration for attacker '{attacker}': {str(e)}"
            )

    # Create attacker agent or pool
    if len(attacker_configs) == 1:
        attacker_agent = create_agent(
            attacker_configs[0],
            action_space_size,
            base_cfg.num_steps,
            base_cfg.env.num_resources,
        )
        attacker_config = attacker_configs[0]
    else:
        # Create a pool configuration without checkpoint paths
        pool_config = DictConfig(
            {
                "type": "PoolRandomAgent",
                "probabilities": sorted_probabilities,
                "agents": {
                    f"agent_{i}": config for i, config in enumerate(attacker_configs)
                },
            }
        )
        # Create individual agents with their configurations
        agents = [
            create_agent(
                config,
                action_space_size,
                base_cfg.num_steps,
                base_cfg.env.num_resources,
            )
            for config in attacker_configs
        ]
        attacker_agent = PoolRandomAgent(agents, sorted_probabilities)
        attacker_config = pool_config

    return {
        "attackers": sorted_attackers,
        "probabilities": sorted_probabilities,
        "run_ids": sorted_run_ids,
        "agent": attacker_agent,
        "config": attacker_config,
    }


def resolve_experiment_id(
    run_id: str, mapping_file: str = "experiment_mappings.csv"
) -> str:
    """Resolve an run ID from either a raw run ID or a named experiment.

    Args:
        run_id: Either a raw run ID or a named experiment in the format 'name:<name>'
        mapping_file: Path to the CSV file containing name to run ID mappings.
                     Defaults to "experiment_mappings.csv".

    Returns:
        The resolved run ID

    Raises:
        ValueError: If the named experiment is not found in the mappings
        FileNotFoundError: If the mapping file does not exist
    """
    if not run_id:
        return None

    if not run_id.startswith("name:"):
        return run_id

    name = run_id[5:]  # Remove 'name:' prefix
    try:
        mappings = pd.read_csv(mapping_file)
        run_id = mappings[mappings["name"] == name]["run_id"].iloc[0]
        return run_id
    except (IndexError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError):
            raise FileNotFoundError(f"Mapping file '{mapping_file}' not found") from e
        raise ValueError(f"Named experiment '{name}' not found in {mapping_file}")


def experiment_id_type(value: str) -> str:
    """Custom type for argparse to handle run IDs.

    Args:
        value: Either a raw run ID or a named experiment in format 'name:<name>',
              or a comma-separated list of these

    Returns:
        The resolved run ID(s)

    Raises:
        argparse.ArgumentTypeError: If any named experiment is not found
    """
    try:
        return parse_run_id_string(value)
    except (ValueError, FileNotFoundError) as e:
        raise argparse.ArgumentTypeError(str(e))


def get_base_parser(
    default_env: str = "episodes=10k_steps=100_players=2_resources=1",
    default_step: str = "train",
) -> argparse.ArgumentParser:
    """Get base argument parser with common arguments.

    Args:
        default_env: Default environment name to use

    Returns:
        ArgumentParser with common arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, default="poolflip")
    parser.add_argument("--pipeline_step", type=str, default=default_step)
    parser.add_argument("--env", type=str, default=default_env)
    parser.add_argument(
        "--defender",
        type=str,
        help="Type of defender agent (e.g. ppo, sleep, etc.)",
    )
    parser.add_argument(
        "--attacker",
        type=str,
        default="sleep",
        help="Single attacker type or comma-separated list of attacker types",
    )
    parser.add_argument(
        "--attacker_probabilities",
        type=str,
        help="Comma-separated list of probabilities for each attacker type. "
        "Must match number of attacker types if provided.",
    )
    parser.add_argument(
        "--defender_run_id",
        type=experiment_id_type,
        help="MLflow run ID for defender model or named run in format 'name:<name>'",
    )
    parser.add_argument(
        "--attacker_run_id",
        type=experiment_id_type,
        help="MLflow run ID for attacker model or named run in format 'name:<name>'. "
        "For multiple attackers, provide comma-separated list matching number of attacker types",
    )
    return parser


def parse_run_id_string(
    run_id_str: Optional[str], mapping_file: str = "experiment_mappings.csv"
) -> Optional[Union[str, List[str]]]:
    """Parse a run ID string that may contain a single run ID or comma-separated list of run IDs.

    This function handles both raw MLflow run IDs and named experiments in the format 'name:<name>'.
    For example:
    - Single run ID: "1234567890abcdef"
    - Single named experiment: "name:my_experiment"
    - Multiple run IDs: "None,name:exp1,name:exp2"
    - Multiple raw IDs: "1234567890abcdef,0987654321fedcba"

    Args:
        run_id_str: String containing either a single run ID or comma-separated list of run IDs.
                   Can be None, in which case None is returned.
        mapping_file: Path to the CSV file containing name to run ID mappings.
                     Defaults to "experiment_mappings.csv".

    Returns:
        If run_id_str is None, returns None.
        If run_id_str contains a single run ID, returns the resolved run ID as a string.
        If run_id_str contains multiple run IDs, returns a list of resolved run IDs.
        Each run ID is resolved using resolve_experiment_id.

    Raises:
        ValueError: If any run ID in the string cannot be resolved
        FileNotFoundError: If the mapping file does not exist
    """
    if not run_id_str:
        return None

    # Split the string into individual run IDs
    run_ids = [rid.strip() for rid in run_id_str.split(",")]

    # Handle "None" values and resolve experiment IDs
    resolved_ids = []
    for rid in run_ids:
        if rid.lower() == "none":
            resolved_ids.append(None)
        else:
            try:
                # Pass the mapping file to resolve_experiment_id
                resolved_ids.append(resolve_experiment_id(rid, mapping_file))
            except ValueError as e:
                raise ValueError(f"Failed to resolve run ID '{rid}': {str(e)}")

    # Return single value if only one run ID, otherwise return list
    return resolved_ids[0] if len(resolved_ids) == 1 else resolved_ids
