import numpy as np

from poolflip.agents.Random import RandomAgent


def test_random_agent_initialization():
    """Test that RandomAgent initializes correctly with different action space sizes."""
    # Test with small action space
    agent1 = RandomAgent(action_space_size=2)
    assert len(agent1.action_space) == 2
    assert np.array_equal(agent1.action_space, np.array([0, 1]))

    # Test with larger action space
    agent2 = RandomAgent(action_space_size=5)
    assert len(agent2.action_space) == 5
    assert np.array_equal(agent2.action_space, np.array([0, 1, 2, 3, 4]))


def test_random_agent_get_action():
    """Test that RandomAgent returns valid actions."""
    action_space_size = 3
    agent = RandomAgent(action_space_size=action_space_size)

    # Test multiple actions
    for _ in range(100):
        action = agent.get_action(np.array([1, 0]))  # Observation doesn't matter
        assert action in agent.action_space
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < action_space_size


def test_random_agent_reset():
    """Test that RandomAgent reset method works (should do nothing)."""
    agent = RandomAgent(action_space_size=2)

    # Get some actions
    actions_before = [agent.get_action(np.array([1, 0])) for _ in range(5)]

    # Reset
    agent.reset()

    # Get some more actions
    actions_after = [agent.get_action(np.array([1, 0])) for _ in range(5)]

    # Both sets of actions should be valid
    for action in actions_before + actions_after:
        assert action in agent.action_space
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < 2


def test_random_agent_action_distribution():
    """Test that RandomAgent's actions are roughly uniformly distributed."""
    action_space_size = 3
    agent = RandomAgent(action_space_size=action_space_size)
    n_samples = 1000

    # Collect actions
    actions = [agent.get_action(np.array([1, 0])) for _ in range(n_samples)]

    # Count occurrences of each action
    counts = np.bincount(actions, minlength=action_space_size)

    # Calculate expected count for uniform distribution
    expected_count = n_samples / action_space_size

    # Check that each action appears roughly the expected number of times
    # Allow for some deviation (within 20% of expected)
    for count in counts:
        assert abs(count - expected_count) < 0.2 * expected_count
