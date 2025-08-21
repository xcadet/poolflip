import numpy as np
import pytest

from poolflip.agents.Periodic import PeriodicAgent
from poolflip.utils import ACTION_FLIP, ACTION_SLEEP, ACTION_UNKNOWN
from poolflip.test_utils import ObservationMocker, set_seed


def test_periodic_agent_initialization():
    """Test that PeriodicAgent initializes correctly with different parameters."""
    # Test with explicit delay
    agent1 = PeriodicAgent(phase=4, delay=2)
    assert agent1.phase == 4
    assert agent1.delay == 2
    assert agent1.time_until_next_flip == 2

    # Test with random delay
    agent2 = PeriodicAgent(phase=4, delay=None)
    assert agent2.phase == 4
    assert agent2.delay is None
    assert 0 <= agent2.time_until_next_flip < 4


@pytest.mark.parametrize(
    "phase, delay",
    [
        (4, 2),
    ],
)
def test_periodic_agent_get_action(phase, delay):
    """Test that PeriodicAgent returns correct actions based on timing."""
    agent = PeriodicAgent(phase=phase, delay=delay)
    assert agent.time_until_next_flip == delay

    for _ in range(delay):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_SLEEP

    # Third step should be flip
    action = agent.get_action(np.array([1, 0]))
    assert action == ACTION_FLIP

    # After flip, should sleep for phase-1 steps
    for _ in range(phase - 1):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_SLEEP

    # Then flip again
    action = agent.get_action(np.array([1, 0]))
    assert action == ACTION_FLIP


def test_periodic_agent_reset():
    """Test that PeriodicAgent reset method works correctly."""
    agent = PeriodicAgent(phase=4, delay=2)

    # Run for a few steps
    for _ in range(3):
        agent.get_action(np.array([1, 0]))

    # Reset
    agent.reset()

    # Should start with initial delay
    assert agent.time_until_next_flip == 2

    # Should follow same pattern as before
    for _ in range(2):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_SLEEP

    action = agent.get_action(np.array([1, 0]))
    assert action == ACTION_FLIP


def test_periodic_agent_repr():
    """Test that PeriodicAgent string representation is correct."""
    agent = PeriodicAgent(phase=4, delay=2)
    expected_repr = "PeriodicAgent(phase=4, delay=2) should play on [2, 6, 10, 14, 18]"
    assert str(agent) == expected_repr


@pytest.mark.parametrize("steps", [10, 100])
@pytest.mark.parametrize("delay", [1, 2, 3])
@pytest.mark.parametrize("phase", [1, 2, 4])
def test_periodic_agent_with_observation_mocker(steps: int, delay: int, phase: int):
    """Test that PeriodicAgent always returns ACTION_SLEEP no matter the observation."""
    set_seed(0)
    agent = PeriodicAgent(phase=phase, delay=delay)
    observation_mocker = ObservationMocker()
    actions = np.full(steps, fill_value=ACTION_UNKNOWN)
    expected_actions = np.full(steps, fill_value=ACTION_SLEEP)
    for ndx in range(delay, steps, phase):
        expected_actions[ndx] = ACTION_FLIP
    for step in range(steps):
        action = agent.get_action(observation_mocker.get_random_observation())
        actions[step] = action
    print("-" * 80)
    print(f"phase: {phase}, delay: {delay}")
    print(f"actions: {actions}")
    print(f"expected_actions: {expected_actions}")
    assert np.all(actions == expected_actions)


# Need to check every internal function
@pytest.mark.parametrize(
    "observation, expected",
    [
        (np.array([1, 0]), True),
        (np.array([0, 1]), False),
    ],
)
def test_own_resource(observation, expected):
    agent = PeriodicAgent(phase=4, delay=2)
    assert agent._owns_resource(observation) == expected


def test_own_resource_unknown_observation():
    agent = PeriodicAgent(phase=4, delay=2)
    with pytest.raises(AssertionError):
        agent._owns_resource(np.array([-1, -1]))


@pytest.mark.parametrize(
    "observation, expected",
    [
        (np.array([1, 0]), True),
        (np.array([0, 1]), True),
        (np.array([-1, -1]), False),
        (np.array([0, -1]), True),
        (np.array([-1, 1]), True),
    ],
)
def test_has_knowledge(observation, expected):
    agent = PeriodicAgent(phase=4, delay=2)
    assert agent._has_knowledge(observation) == expected
