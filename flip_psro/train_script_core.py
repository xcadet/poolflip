# train_script_core.py
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from flip_psro.experiment import run_experiment_with_config
from poolflip.agents import create_agent


def load_early_stopping_config(config_path: str) -> DictConfig:
    """Load early stopping configuration from specified file.

    Args:
        config_path: Path to the early stopping configuration file

    Returns:
        DictConfig containing early stopping parameters
    """
    path = Path(config_path)
    if not path.exists():
        raise ValueError(
            f"Early stopping configuration file not found at {config_path}"
        )
    return OmegaConf.load(path)


def run_training_job(
    cfg: DictConfig,
    defender_config: DictConfig,
    attacker_config: DictConfig,
    action_space_size: int,
):
    """Run a training job using the common experiment infrastructure.

    Args:
        cfg: Base configuration for the experiment
        defender_config: Configuration for the defender agent
        attacker_config: Configuration for the attacker agent
        action_space_size: Size of the action space
    """
    defender = create_agent(
        defender_config, action_space_size, cfg.num_steps, cfg.env.num_resources
    )
    attacker = create_agent(
        attacker_config, action_space_size, cfg.num_steps, cfg.env.num_resources
    )

    agents = {"defender": defender, "attacker": attacker}
    # Run the experiment using the common infrastructure
    run_experiment_with_config(cfg, agents, experiment_type="train", tags=["train"])
