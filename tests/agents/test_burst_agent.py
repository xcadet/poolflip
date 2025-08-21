import numpy as np
import pytest

from poolflip.agents.Burst import BurstAgent
from poolflip.utils import ACTION_FLIP, ACTION_SLEEP, ACTION_UNKNOWN
from poolflip.test_utils import ObservationMocker, set_seed


def test_burst_agent_initialization():
    """Test that BurstAgent initializes correctly with different parameters."""
    # Test with explicit delay
    agent1 = BurstAgent(phase=4, delay=2, burst=3)
    assert agent1.phase == 4
    assert agent1.delay == 2
    assert agent1.burst == 3
    assert agent1.time_until_next_flip == 2
    assert agent1.burst_counter == 0

    # Test with random delay
    agent2 = BurstAgent(phase=4, delay=None, burst=3)
    assert agent2.phase == 4
    assert agent2.delay is None
    assert agent2.burst == 3
    assert 0 <= agent2.time_until_next_flip < 4


def action_to_human_str(action: int) -> str:
    if action == ACTION_SLEEP:
        return "S"
    elif action == ACTION_FLIP:
        return "F"
    else:
        return "U"


@pytest.mark.parametrize(
    "phase, delay, burst",
    [
        (4, 2, 3),
    ],
)
def test_burst_agent_get_action(phase, delay, burst):
    """Test that BurstAgent returns correct actions based on timing and burst."""
    agent = BurstAgent(phase=phase, delay=delay, burst=burst)

    global_counter = 0

    actions = []

    # First two steps should be sleep
    for _ in range(delay):
        action = agent.get_action(np.array([1, 0]))
        assert (
            action == ACTION_SLEEP
        ), f"Global counter: {global_counter}, actions: {actions}"
        global_counter += 1
        actions.append(action_to_human_str(action))

    # Next three steps should be flip (burst)
    for _ in range(burst):
        action = agent.get_action(np.array([1, 0]))
        assert (
            action == ACTION_FLIP
        ), f"Global counter: {global_counter}, actions: {actions}"
        global_counter += 1
        actions.append(action_to_human_str(action))

    # Should sleep until next phase
    for _ in range(phase - 1):
        action = agent.get_action(np.array([1, 0]))
        assert (
            action == ACTION_SLEEP
        ), f"Global counter: {global_counter}, actions: {actions}"
        global_counter += 1
        actions.append(action_to_human_str(action))

    # Then burst again
    for _ in range(burst):
        action = agent.get_action(np.array([1, 0]))
        assert (
            action == ACTION_FLIP
        ), f"Global counter: {global_counter}, actions: {actions}"
        global_counter += 1
        actions.append(action_to_human_str(action))


@pytest.mark.parametrize(
    "phase, delay, burst",
    [
        (4, 2, 3),
    ],
)
def test_burst_agent_reset(phase: int, delay: int, burst: int):
    """Test that BurstAgent reset method works correctly."""
    agent = BurstAgent(phase=phase, delay=delay, burst=burst)
    few_steps = 5

    # Run for a few steps
    for _ in range(few_steps):
        agent.get_action(np.array([1, 0]))

    # Reset
    agent.reset()

    # Should start with initial delay
    assert agent.time_until_next_flip == delay
    assert agent.burst_counter == 0

    # Should follow same pattern as before
    for _ in range(delay):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_SLEEP

    for _ in range(burst):
        action = agent.get_action(np.array([1, 0]))
        assert action == ACTION_FLIP


def test_burst_agent_repr():
    """Test that BurstAgent string representation is correct."""
    agent = BurstAgent(phase=4, delay=2, burst=3)
    expected_repr = "BurstAgent(phase=4, delay=2, burst=3)"
    assert str(agent) == expected_repr


def _create_expected_actions(
    steps: int, phase: int, delay: int, burst: int
) -> np.ndarray[int]:
    expected_actions = np.full(steps, fill_value=ACTION_SLEEP)
    ndx = delay
    while ndx < steps:
        for _ in range(burst):
            expected_actions[ndx] = ACTION_FLIP
            ndx += 1
            if ndx >= steps:
                break
        ndx += phase - 1
    return expected_actions


@pytest.mark.parametrize("steps", [10, 100])
@pytest.mark.parametrize("phase", [1, 2, 4])
@pytest.mark.parametrize("delay", [1, 2, 3])
@pytest.mark.parametrize("burst", [1, 2, 3])
def test_burst_agent_with_observation_mocker(
    steps: int, phase: int, delay: int, burst: int
):
    """Test that BurstAgent always returns ACTION_SLEEP no matter the observation."""
    set_seed(0)
    agent = BurstAgent(phase=phase, delay=delay, burst=burst)
    observation_mocker = ObservationMocker()
    actions = np.full(steps, fill_value=ACTION_UNKNOWN)
    expected_actions = _create_expected_actions(steps, phase, delay, burst)
    for step in range(steps):
        observation = observation_mocker.get_random_observation()
        action = agent.get_action(observation)
        actions[step] = action
    print("-" * 80)
    print(f"phase: {phase}, delay: {delay}, burst: {burst}")
    print(f"actions: {actions}")
    print(f"expected_actions: {expected_actions}")
    np.testing.assert_array_equal(actions, expected_actions)
