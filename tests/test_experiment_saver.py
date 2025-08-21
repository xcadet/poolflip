from pathlib import Path
import tempfile
import pandas as pd

from poolflip.wrappers.envs.ExperimentSaver import ExperimentSaverParallelWrapper
from poolflip.agents.Random import RandomAgent
from poolflip.test_utils import setup_marl_env


def test_experiment_saver_saves_all_episodes():
    """Test that the experiment saver saves data for all episodes including the last one."""
    # Create a temporary directory for test data
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # Create a simple environment with random agents
        action_space_size = 3
        agents = {
            "defender": RandomAgent(action_space_size),
            "attacker": RandomAgent(action_space_size),
        }

        # Set up environment with proper configuration
        env = setup_marl_env(
            agents=agents,
            num_resources=1,
            num_players=2,
            max_num_steps=5,
            num_global_actions=1,
        )

        # Wrap with experiment saver
        wrapped_env = ExperimentSaverParallelWrapper(env, tmp_path)

        # Run 3 episodes
        num_episodes = 3

        for _ in range(num_episodes):
            observations, _ = wrapped_env.reset()
            for _ in range(env.max_num_steps):
                actions = {
                    agent_name: wrapped_env.agent_name_to_agent[agent_name].get_action(
                        observations[agent_name]
                    )
                    for agent_name in wrapped_env.agents
                }
                observations, rewards, terminations, truncations, _ = wrapped_env.step(
                    actions
                )
                if any(terminations.values()) or any(truncations.values()):
                    break
        wrapped_env.reset()

        # Check that we have the correct number of lines in the saved files
        for agent_name in ["defender", "attacker"]:
            # Check rewards file
            rewards_file = tmp_path / f"player_{agent_name}_rewards.csv"
            assert rewards_file.exists(), f"Rewards file for {agent_name} not found"
            rewards_df = pd.read_csv(rewards_file)
            assert (
                len(rewards_df) == num_episodes
            ), f"Expected {num_episodes} episodes in rewards file, got {len(rewards_df)}"

            # Check actions file
            actions_file = tmp_path / f"player_{agent_name}_global_actions.csv"
            assert actions_file.exists(), f"Actions file for {agent_name} not found"
            actions_df = pd.read_csv(actions_file)
            assert (
                len(actions_df) == num_episodes
            ), f"Expected {num_episodes} episodes in actions file, got {len(actions_df)}"

            # Check that episode indices are correct
            assert list(rewards_df["episode_ndx"]) == list(
                range(num_episodes)
            ), f"Unexpected episode indices in rewards file: {list(rewards_df['episode_ndx'])}"
            assert list(actions_df["episode_ndx"]) == list(
                range(num_episodes)
            ), f"Unexpected episode indices in actions file: {list(actions_df['episode_ndx'])}"
