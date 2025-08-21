from pathlib import Path

import numpy as np
import torch

from poolflip.test_utils import ObservationMocker
from poolflip.agents.ppo.PPOAgent import PPOAgent


def test_ppo_agent_initialization():
    """Test that PPOAgent initializes correctly with different parameters."""
    # Test with basic parameters
    max_memory = 1000
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=max_memory,
        trainable=True,
    )

    assert agent.input_dims == (max_memory + 1) * 2
    assert len(agent.action_space) == 2
    assert agent.num_resources == 1
    assert agent.num_agents == 2
    assert agent.max_memory == max_memory
    assert agent.trainable is True
    policy = agent.policy
    assert isinstance(policy, torch.nn.Module)


def test_ppo_agent_get_action():
    """Test that PPOAgent returns valid actions."""
    observation_mocker = ObservationMocker()
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
    )

    # Test with different observations
    observations = [observation_mocker.get_random_observation() for _ in range(4)]

    for obs in observations:
        action = agent.get_action(obs)
        assert action in agent.action_space
        assert isinstance(action, (int, np.integer))


def test_ppo_agent_reset():
    """Test that PPOAgent reset method works correctly."""
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
    )

    observation_mocker = ObservationMocker()
    # Run for a few steps
    for _ in range(5):
        agent.get_action(observation_mocker.get_random_observation())
        agent.store(reward=1.0, done=False)

    # Reset
    agent.reset()
    agent.clear_memory()

    # Memory should be cleared
    assert len(agent.memory) == 0


def test_ppo_agent_store():
    """Test that PPOAgent correctly stores experiences."""
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
    )

    # Store some experiences
    observation_mocker = ObservationMocker()
    for _ in range(5):
        agent.get_action(observation_mocker.get_random_observation())
        agent.store(reward=1.0, done=False)

    assert len(agent.memory) == 5


def test_ppo_agent_save_load():
    """Test that PPOAgent can save and load its state."""
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
        deterministic=True,
    )

    # Save agent state
    save_path = Path("test_ppo_agent.pth")
    agent.save(save_path)

    # Create new agent and load state
    new_agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
        checkpoint_path=save_path,
        deterministic=True,
    )

    # Test that both agents give same action for same input
    observation_mocker = ObservationMocker()
    obs = observation_mocker.get_random_observation()
    action1 = agent.get_action(obs)
    action2 = new_agent.get_action(obs)
    assert action1 == action2

    # Clean up
    save_path.unlink()


def test_ppo_agent_train_eval_modes():
    """Test that PPOAgent correctly switches between train and eval modes."""
    agent = PPOAgent(
        input_dims=4,
        action_space=np.arange(2),
        num_resources=1,
        num_agents=2,
        max_memory=1000,
        trainable=True,
    )

    # Should start in train mode
    assert agent.trainable is True

    # Switch to eval mode
    agent.set_trainable(False)
    assert agent.trainable is False

    # Switch back to train mode
    agent.set_trainable(True)
    assert agent.trainable is True
