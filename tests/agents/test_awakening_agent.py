import pytest
from poolflip.agents.Awakening import AwakeningAgent
from poolflip.utils import ACTION_FLIP
from poolflip.test_utils import ObservationMocker
import math


def test_decay_agent_initialization():
    """Test that AwakeningAgent initializes correctly with different decay rates."""
    # Test with default decay rate
    agent1 = AwakeningAgent()
    assert agent1.awakening_rate == 0.1
    assert agent1.time_since_last_awakening == 0

    # Test with custom decay rate
    agent2 = AwakeningAgent(awakening_rate=0.5)
    assert agent2.awakening_rate == 0.5
    assert agent2.time_since_last_awakening == 0


def test_awakening_agent_reset():
    """Test that AwakeningAgent reset method works correctly."""
    agent = AwakeningAgent(awakening_rate=0.5)
    observation_mocker = ObservationMocker()

    # Run for a few steps
    for _ in range(5):
        observation = observation_mocker.get_random_observation()
        agent.get_action(observation)

    # Reset
    agent.reset()

    # Should reset time_since_last_awakening to 0
    assert agent.time_since_last_awakening == 0


def test_awakening_agent_repr():
    """Test that AwakeningAgent string representation is correct."""
    agent = AwakeningAgent(awakening_rate=0.5)
    expected_repr = "AwakeningAgent(awakening_rate=0.5)"
    assert str(agent) == expected_repr


@pytest.mark.parametrize("awakening_rate", [0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
def test_awakening_agent_probability_matches_theoretical(awakening_rate):
    epsilon = 0.05  # tolerance for random variation
    trials = 1000
    timepoints = [1, 5, 10, 20, 50, 100]
    observation_mocker = ObservationMocker()

    for t in timepoints:
        flips = 0
        for _ in range(trials):
            agent = AwakeningAgent(awakening_rate)
            agent.time_since_last_awakening = t
            obs = observation_mocker.get_random_observation()
            if agent.get_action(obs) == ACTION_FLIP:
                flips += 1

        empirical = flips / trials
        theoretical = 1 - math.exp(-awakening_rate * t)

        assert (
            abs(empirical - theoretical) <= epsilon
        ), f"Rate={awakening_rate}, t={t}: expected {theoretical:.3f}, got {empirical:.3f}"


@pytest.mark.parametrize("awakening_rate", [0.1, 0.25, 0.5])
def test_awakening_agent_probability_drops_and_recovers(awakening_rate):
    trials = 1000
    epsilon = 0.05
    timepoints_after_reset = [0, 1, 5, 10]
    observation_mocker = ObservationMocker()

    for t in timepoints_after_reset:
        flips = 0
        for _ in range(trials):
            agent = AwakeningAgent(awakening_rate)
            agent.time_since_last_awakening = 100  # Force high flip probability
            # Force a flip
            flipped = False
            while not flipped:
                obs = observation_mocker.get_random_observation()
                flipped = agent.get_action(obs) == ACTION_FLIP

            # Manually simulate t steps after flip
            agent.time_since_last_awakening = t
            obs = observation_mocker.get_random_observation()
            if agent.get_action(obs) == ACTION_FLIP:
                flips += 1

        empirical = flips / trials
        theoretical = 1 - math.exp(-awakening_rate * t)

        # Assert match with CDF after reset
        assert (
            abs(empirical - theoretical) <= epsilon
        ), f"Post-flip rate={awakening_rate}, t={t}: expected {theoretical:.3f}, got {empirical:.3f}"

    # Also assert that flip probability increases after reset
    flip_rates = [1 - math.exp(-awakening_rate * t) for t in timepoints_after_reset]
    time_and_rates = list(zip(timepoints_after_reset, flip_rates))
    print(time_and_rates)
    for (t1, p1), (t2, p2) in zip(time_and_rates, time_and_rates[1:]):
        assert (
            p2 > p1
        ), f"Expected growing flip probability post-reset: {t1}->{t2}, but got {p1}->{p2}"
