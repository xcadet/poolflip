import numpy as np

from poolflip.agents.PeriodicAggressiveCheck import PeriodicAggressiveCheckAgent
from poolflip.utils import ACTION_CHECK, ACTION_FLIP, ACTION_SLEEP
from poolflip.test_utils import ObservationMocker


def test_periodic_check_agent_initialization():
    """Test that PeriodicCheckAgent initializes correctly with different parameters."""
    # Test with explicit delay
    agent1 = PeriodicAggressiveCheckAgent(phase=4, delay=2)
    assert agent1.phase == 4
    assert agent1.delay == 2
    assert agent1.time_until_next_flip == 2
    assert agent1.next_action == ACTION_CHECK

    # Test with random delay
    agent2 = PeriodicAggressiveCheckAgent(phase=4, delay=None)
    assert agent2.phase == 4
    assert agent2.delay is None
    assert 0 <= agent2.time_until_next_flip < 4
    assert agent2.next_action == ACTION_CHECK


def test_periodic_aggressive_check_agent_get_action_already_owns():
    """Test that PeriodicCheckAgent returns correct actions based on timing and checks."""
    phase: int = 4
    delay: int = 2
    agent = PeriodicAggressiveCheckAgent(phase=phase, delay=delay)
    observation_mocker = ObservationMocker()

    # First two steps should be sleep
    for _ in range(delay):
        observation = observation_mocker.get_unknown_observation()
        # Since we have not played we can't know the status of the resource.
        action = agent.get_action(observation)
        # And it is our delay phase so we should sleep
        assert action == ACTION_SLEEP

    # Third step should be check
    unknown_observation = observation_mocker.get_unknown_observation()
    # We still have not played so we can't know the status of the resource.
    action = agent.get_action(unknown_observation)  # Not owner
    assert action == ACTION_CHECK
    # We just played check so now we know the status
    # We force the first check then we phase
    owned_observation = observation_mocker.get_owned_observation_no_opponent_flip_since(
        5
    )
    action = agent.get_action(owned_observation)
    # We should sleep because we are not supposed to play yet.
    # But our next action should be check because we flipped and we possess the resource.
    assert action == ACTION_SLEEP
    assert agent.next_action == ACTION_CHECK
    for _ in range(1, phase - 1):
        action = agent.get_action(unknown_observation)
        assert action == ACTION_SLEEP
        assert agent.next_action == ACTION_CHECK
    # We are done waiting for our phase
    action = agent.get_action(unknown_observation)
    # We should  check because we had the resource
    assert action == ACTION_CHECK
    # We should set the next action to check since we just played
    assert agent.next_action == ACTION_CHECK
    # Now lets say we do not own the resource
    not_owned_observation = observation_mocker.get_not_owned_observation()
    action = agent.get_action(not_owned_observation)
    assert action == ACTION_FLIP
    assert agent.next_action == ACTION_FLIP


def test_periodic_aggressive_check_agent_get_action_not_owned():
    """Test that PeriodicCheckAgent returns correct actions based on timing and checks."""
    phase: int = 4
    delay: int = 2
    agent = PeriodicAggressiveCheckAgent(phase=phase, delay=delay)
    observation_mocker = ObservationMocker()

    # First two steps should be sleep
    for _ in range(delay):
        observation = observation_mocker.get_unknown_observation()
        # Since we have not played we can't know the status of the resource.
        action = agent.get_action(observation)
        # And it is our delay phase so we should sleep
        assert action == ACTION_SLEEP

    # Third step should be check
    unknown_observation = observation_mocker.get_unknown_observation()
    # We still have not played so we can't know the status of the resource.
    action = agent.get_action(unknown_observation)  # Not owner
    assert action == ACTION_CHECK
    # We just played check so now we know the status
    # We force the first check then we phase
    not_owned_observation = observation_mocker.get_not_owned_observation()
    action = agent.get_action(not_owned_observation)
    # We should sleep because we are not supposed to play yet.
    # But our next action should be check because we flipped and we possess the resource.
    assert action == ACTION_FLIP
    assert agent.next_action == ACTION_FLIP
    for _ in range(1, phase - 1):
        action = agent.get_action(unknown_observation)
        assert action == ACTION_SLEEP
        assert agent.next_action == ACTION_FLIP
    # We are done waiting for our phase
    action = agent.get_action(unknown_observation)
    # We should  check because we had the resource
    assert action == ACTION_FLIP
    # We should set the next action to check since we just played
    assert agent.next_action == ACTION_CHECK
    # Now lets say we do not own the resource
    not_owned_observation = observation_mocker.get_not_owned_observation()
    action = agent.get_action(not_owned_observation)
    assert action == ACTION_FLIP
    assert agent.next_action == ACTION_FLIP


def test_periodic_aggressive_check_agent_reset():
    """Test that PeriodicAggressiveCheckAgent reset method works correctly."""
    agent = PeriodicAggressiveCheckAgent(phase=4, delay=2)

    # Run for a few steps
    for _ in range(5):
        agent.get_action(np.array([1, 0]))

    # Reset
    agent.reset()

    # Should start with initial delay
    assert agent.time_until_next_flip == 2
    assert agent.next_action == ACTION_CHECK

    # Should follow same pattern as before
    for _ in range(2):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_SLEEP

    action = agent.get_action(np.array([1, 0]))
    assert action == ACTION_CHECK


def test_periodic_aggressive_check_agent_repr():
    """Test that PeriodicAggressiveCheckAgent string representation is correct."""
    agent = PeriodicAggressiveCheckAgent(phase=4, delay=2)
    expected_repr = "PeriodicAggressiveCheckAgent(phase=4, delay=2)"
    assert str(agent) == expected_repr
