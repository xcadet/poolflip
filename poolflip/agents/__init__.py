from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from poolflip.agents.Burst import BurstAgent
from poolflip.agents.ppo.PPOAgent import PPOAgent
from poolflip.agents.Awakening import AwakeningAgent
from poolflip.agents.Periodic import PeriodicAgent
from poolflip.agents.PeriodicAggressiveCheck import PeriodicAggressiveCheckAgent
from poolflip.agents.PeriodicCheck import PeriodicCheckAgent
from poolflip.agents.PoolRandomAgent import PoolRandomAgent
from poolflip.agents.Random import RandomAgent
from poolflip.agents.Retaliating import RetaliatingAgent
from poolflip.agents.Sleep import SleepAgent
from poolflip.agents.UnbeatablePeriodicAggressiveCheck import (
    UnbeatablePeriodicAggressiveCheckAgent,
)


def create_agent(
    agent_cfg: DictConfig, action_space_size: int, num_steps: int, num_resources: int
) -> Any:
    """
    Factory function to create an agent based on its configuration.

    Args:
        agent_cfg: Agent configuration
        action_space_size: Size of the action space
        num_steps: Number of steps to run the agent
        num_resources: Number of resources to create the agent for

    Returns:
        An instance of the configured agent
    """
    print(f"Creating agent with config: {agent_cfg}")
    print(f"Agent type: {agent_cfg.type}")
    print(f"Config type: {type(agent_cfg)}")
    print(f"Config contents: {OmegaConf.to_yaml(agent_cfg)}")
    print(f"Action space size: {action_space_size}")
    print(f"Number of steps: {num_steps}")
    print(f"Number of resources: {num_resources}")

    agent_type = agent_cfg.type
    # Need to rebind the checkpoints
    if agent_type == "PoolRandomAgent":
        # Create individual agents from the pool configuration
        agents = []
        for (agent_id, agent_config) in agent_cfg.agents.items():
            print(f"Creating agent {agent_id} with config: {agent_config}")
            agent = create_agent(
                agent_config, action_space_size, num_steps, num_resources
            )
            agents.append(agent)
        return PoolRandomAgent(agents, agent_cfg.probabilities)
    elif agent_type == "PPOAgent":
        return PPOAgent(
            input_dims=agent_cfg.input_dims,
            action_space=np.arange(action_space_size),
            num_resources=agent_cfg.num_resources,
            num_agents=agent_cfg.num_agents,
            max_memory=agent_cfg.max_memory,
            trainable=agent_cfg.trainable,
            checkpoint_path=agent_cfg.checkpoint_path,
            time_step_update=agent_cfg.update_every_k_episodes * num_steps,
            lr=agent_cfg.lr,
            deterministic_eval=agent_cfg.deterministic_eval,
        )
    elif agent_type == "SleepAgent":
        assert num_resources == 1, "SleepAgent only supports one resource"
        return SleepAgent()
    elif agent_type == "PeriodicAgent":
        return PeriodicAgent(
            phase=agent_cfg.phase, delay=agent_cfg.delay, num_resources=num_resources
        )
    elif agent_type == "RandomAgent":
        assert num_resources == 1, "RandomAgent only supports one resource"
        return RandomAgent(action_space_size=action_space_size)
    elif agent_type == "BurstAgent":
        # assert num_resources == 1, "BurstAgent only supports one resource"
        return BurstAgent(
            phase=agent_cfg.phase,
            delay=agent_cfg.delay,
            burst=agent_cfg.burst,
            num_resources=num_resources,
        )
    elif agent_type == "RetaliatingAgent":
        assert num_resources == 1, "RetaliatingAgent only supports one resource"
        return RetaliatingAgent(phase=agent_cfg.phase, delay=agent_cfg.delay)
    elif agent_type == "AwakeningAgent":
        assert num_resources == 1, "AwakeningAgent only supports one resource"
        return AwakeningAgent(awakening_rate=agent_cfg.awakening_rate)
    elif agent_type == "PeriodicCheckAgent":
        assert num_resources == 1, "PeriodicCheckAgent only supports one resource"
        return PeriodicCheckAgent(phase=agent_cfg.phase, delay=agent_cfg.delay)
    elif agent_type == "PeriodicAggressiveCheck":
        # assert num_resources == 1, "PeriodicAggressiveCheck only supports one resource"
        return PeriodicAggressiveCheckAgent(
            phase=agent_cfg.phase, delay=agent_cfg.delay, num_resources=num_resources
        )
    elif agent_type == "UnbeatablePeriodicAggressiveCheck":
        assert (
            num_resources == 1
        ), "UnbeatablePeriodicAggressiveCheck only supports one resource"
        return UnbeatablePeriodicAggressiveCheckAgent(delay=agent_cfg.delay)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
