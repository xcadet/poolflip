import numpy as np
import pytest

from poolflip.agents.Sleep import SleepAgent
from poolflip.utils import ACTION_SLEEP, ACTION_UNKNOWN
from poolflip.test_utils import ObservationMocker


def test_sleep_agent_initialization():
    """Test that SleepAgent initializes correctly."""
    agent = SleepAgent()
    assert agent is not None


def test_sleep_agent_get_action():
    """Test that SleepAgent always returns ACTION_SLEEP."""
    agent = SleepAgent()
    # Test with different observation types
    observations = [
        np.array([1, 0]),  # Binary observation
        np.array([0, 1]),  # Binary observation
        np.array([1, 1]),  # Binary observation
        np.array([0, 0]),  # Binary observation
        np.array([1, 2, 3, 4]),  # Longer observation
    ]

    for obs in observations:
        action = agent.get_action(obs)
        assert action == ACTION_SLEEP, f"Expected ACTION_SLEEP, got {action}"


def test_sleep_agent_reset():
    """Test that SleepAgent reset method works (should do nothing)."""
    agent = SleepAgent()
    # Reset should not raise any errors
    agent.reset()

    # After reset, agent should still return ACTION_SLEEP
    action = agent.get_action(np.array([1, 0]))
    assert action == ACTION_SLEEP


def test_sleep_agent_repr():
    """Test that SleepAgent string representation is correct."""
    agent = SleepAgent()
    assert str(agent) == "SleepAgent"


@pytest.mark.parametrize("steps", [10, 100])
def test_sleep_with_observation_mocker(steps: int):
    """Test that SleepAgent always returns ACTION_SLEEP no matter the observation."""
    agent = SleepAgent()
    observation_mocker = ObservationMocker()
    actions = np.full(steps, fill_value=ACTION_UNKNOWN)
    expected_actions = np.full(steps, fill_value=ACTION_SLEEP)
    for step in range(steps):
        action = agent.get_action(observation_mocker.get_random_observation())
        actions[step] = action

    assert np.all(actions == expected_actions)
