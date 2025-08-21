from poolflip.agents.Retaliating import RetaliatingAgent
import pytest
from poolflip.test_utils import setup_marl_env
import numpy as np
from poolflip.agents.Sleep import SleepAgent
from poolflip.agents.Periodic import PeriodicAgent

_DEBUG = True


@pytest.mark.parametrize("phase", [10, 20])
@pytest.mark.parametrize("delay", [5, 10])
def test_constructor(phase, delay):
    agent = RetaliatingAgent(phase=phase, delay=delay)
    assert agent.original_phase == phase
    assert agent.min_phase == max(1, phase // 2)
    assert agent.max_phase == phase
    assert agent.steps_since_own_flip == -1
    assert agent.debug is False


def test_get_action_no_opponent_flip():
    num_steps = 10
    phase = 4
    agent = RetaliatingAgent(phase=phase, delay=2)
    # We are going to play 10 steps against a SleepAgent
    agents = {"defender": agent, "attacker": SleepAgent()}
    env = setup_marl_env(
        agents=agents,
        max_num_steps=num_steps,
        render_mode="console",
    )
    observations, infos = env.reset()
    phases = []
    for step_ndx in range(num_steps):
        observations, rewards, dones, truncations, infos = env.step(
            {
                "defender": agent.get_action(observations["defender"]),
                "attacker": SleepAgent().get_action(observations["attacker"]),
            }
        )
        phases.append(agent.phase)
    expected_phases = np.full(num_steps, phase)
    np.testing.assert_array_equal(phases, expected_phases)


def print_aligned_tables(*tables):
    """
    Prints any number of 1D or 2D integer tables, each aligned and separated by a blank line.
    Handles variable widths properly by computing them before printing.
    """
    normalized_tables = []

    # First pass: normalize tables to 2D and compute max widths
    max_widths = []
    for table in tables:
        # Normalize to 2D
        if isinstance(table[0], int):
            table = [table]
        normalized_tables.append(table)

        # Find max width in this table
        width = max(len(str(num)) for row in table for num in row)
        max_widths.append(width)
    max_width = max(max_widths)

    # Second pass: print with proper formatting
    for table in normalized_tables:
        for row in table:
            formatted_row = " ".join(f"{num:>{max_width}}" for num in row)
            print(formatted_row)
        # print()  # blank line between tables


def test_opponent_flips_always_flips():
    num_steps = 20
    phase = 4
    min_phase = max(1, phase // 2)
    defender = RetaliatingAgent(phase=phase, delay=2, debug=_DEBUG)
    attacker = PeriodicAgent(phase=2, delay=1)
    agents = {
        "defender": defender,
        "attacker": attacker,
    }
    env = setup_marl_env(agents, max_num_steps=num_steps)
    observations, infos = env.reset()
    phases = []
    defender_actions = []
    attacker_actions = []
    for step_ndx in range(num_steps):
        defender_action = defender.get_action(observations["defender"])
        attacker_action = attacker.get_action(observations["attacker"])
        defender_actions.append(defender_action)
        attacker_actions.append(attacker_action)
        observations, rewards, dones, truncations, infos = env.step(
            {
                "defender": defender_action,
                "attacker": attacker_action,
            }
        )
        phases.append(defender.phase)
    print_aligned_tables(
        defender_actions,
        attacker_actions,
        defender._mem_owns_resource,
        defender._mem_steps_since_opponent_flip,
    )
    expected = np.array([4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
    assert min(phases) == min_phase
    np.testing.assert_array_equal(phases, expected)


def test_opponent_flips_always_flips_then_sleep_for_check():
    num_steps = 20
    phase = 4
    max(1, phase // 2)
    defender = RetaliatingAgent(phase=phase, delay=2, debug=_DEBUG)
    attacker = PeriodicAgent(phase=2, delay=1)
    agents = {
        "defender": defender,
        "attacker": attacker,
    }
    env = setup_marl_env(agents, max_num_steps=num_steps)
    observations, infos = env.reset()
    phases = []
    defender_actions = []
    attacker_actions = []
    for step_ndx in range(num_steps):
        if step_ndx == num_steps // 2:
            attacker = SleepAgent()
        defender_action = defender.get_action(observations["defender"])
        attacker_action = attacker.get_action(observations["attacker"])
        defender_actions.append(defender_action)
        attacker_actions.append(attacker_action)
        observations, rewards, dones, truncations, infos = env.step(
            {
                "defender": defender_action,
                "attacker": attacker_action,
            }
        )
        phases.append(defender.phase)
    print(phases)


def test_opponent_flips_always_flips_then_sleep_then_attacks():
    debug = True
    num_steps = 30
    phase = 4
    max(1, phase // 2)
    defender = RetaliatingAgent(phase=phase, delay=2, debug=debug)
    attacker = PeriodicAgent(phase=2, delay=1)
    agents = {
        "defender": defender,
        "attacker": attacker,
    }
    env = setup_marl_env(agents, max_num_steps=num_steps)
    observations, infos = env.reset()
    phases = []
    defender_actions = []
    attacker_actions = []
    switched_to_sleep = -1
    switched_to_periodic = -1
    for step_ndx in range(num_steps):
        if step_ndx == num_steps // 3:
            attacker = SleepAgent()
            switched_to_sleep = step_ndx
        if step_ndx == num_steps // 3 * 2:
            attacker = PeriodicAgent(phase=3, delay=0)
            switched_to_periodic = step_ndx
        defender_action = defender.get_action(observations["defender"])
        attacker_action = attacker.get_action(observations["attacker"])
        defender_actions.append(defender_action)
        attacker_actions.append(attacker_action)
        observations, rewards, dones, truncations, infos = env.step(
            {
                "defender": defender_action,
                "attacker": attacker_action,
            }
        )
        phases.append(defender.phase)
    tighten_phase_1 = np.array([4, 4, 4, 3, 3, 3, 2, 2, 2, 2])
    # relax_phase_2 = np.array([2, 2, 3, 3, 3, 4, 4, 4, 4, 4])
    relax_phase_2 = np.array([2, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    tighten_phase_3 = np.array([4, 4, 4, 4, 4, 3, 3, 3, 2, 2])
    all_combined = np.concatenate([tighten_phase_1, relax_phase_2, tighten_phase_3])

    if debug:
        print_aligned_tables(
            defender_actions,
            attacker_actions,
            defender._mem_owns_resource,
            defender._mem_steps_since_opponent_flip,
            phases,
        )
        print(
            len(phases[:switched_to_sleep]),
            len(phases[switched_to_sleep:switched_to_periodic]),
            len(phases[switched_to_periodic:]),
        )
        print(
            "{}|{}|{}".format(
                tighten_phase_1.tolist(),
                relax_phase_2.tolist(),
                tighten_phase_3.tolist(),
            )
        )
        print(
            "{}|{}|{}".format(
                phases[:switched_to_sleep],
                phases[switched_to_sleep:switched_to_periodic],
                phases[switched_to_periodic:],
            )
        )
        print(
            "{}|{}|{}".format(
                defender_actions[:switched_to_sleep],
                defender_actions[switched_to_sleep:switched_to_periodic],
                defender_actions[switched_to_periodic:],
            )
        )
        print(
            "{}|{}|{}".format(
                attacker_actions[:switched_to_sleep],
                attacker_actions[switched_to_sleep:switched_to_periodic],
                attacker_actions[switched_to_periodic:],
            )
        )
    np.testing.assert_array_equal(phases[:switched_to_sleep], tighten_phase_1)
    np.testing.assert_array_equal(
        phases[switched_to_sleep:switched_to_periodic], relax_phase_2
    )
    np.testing.assert_array_equal(phases[switched_to_periodic:], tighten_phase_3)
    np.testing.assert_array_equal(phases, all_combined)
