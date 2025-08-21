import numpy as np

from poolflip.utils import (
    ACTION_UNKNOWN,
    ATTACKER_NAME,
    CONTEST_RESOURCES_ACTIONS,
    DEFAULT_ACTIONS_TO_COSTS,
    DEFAULT_RESOURCE_GAIN,
    DEFENDER_NAME,
    NON_CONTEST_RESOURCES_ACTIONS,
    RESOURCE_OBSERVATION_SIZE,
    REVEAL_KNOWLEDGE_ACTIONS,
)


def ownership_resolution(current_owner: int, actions: np.ndarray[int]):
    current_owner_action = actions[current_owner]
    # Current owner wins if they are contesting
    if current_owner_action in CONTEST_RESOURCES_ACTIONS:
        return current_owner
    else:
        # If the current owner is not contesting, we get all contesting agents
        contesting_agents = np.where(np.isin(actions, CONTEST_RESOURCES_ACTIONS))[0]
        if len(contesting_agents) > 0:
            return np.random.choice(contesting_agents).item()
        else:
            return current_owner


class Resource:
    def __init__(
        self,
        starting_owner: int,
        num_players: int,
        name_to_ndx: dict[str, int],
        max_steps: int,
        gain: float = DEFAULT_RESOURCE_GAIN,
        actions_to_costs: dict[int, float] = DEFAULT_ACTIONS_TO_COSTS,
    ):
        # Bind external first
        self.starting_owner: int = starting_owner
        self.num_players: int = num_players
        self.all_agents: np.ndarray[int] = np.arange(num_players)
        self.name_to_ndx: dict[str, int] = name_to_ndx
        self.max_steps: int = max_steps
        self.actions_to_costs: dict[int, float] = actions_to_costs
        self.gain: float = gain

        # Bind internal
        self.owner: int = self._get_starting_owner()
        self.times_since_last_ownership: np.ndarray[
            int
        ] = self._get_initial_times_since_last_ownership()
        self.last_actions: np.ndarray[int] = self._get_init_last_actions()

    def get_knowledge_for_agent(self, agent_ndx: int):
        assert agent_ndx in self.all_agents, f"Invalid agent index: {agent_ndx}"
        agent_observation = np.full(RESOURCE_OBSERVATION_SIZE, -1, dtype=int)
        action_last_index = self.last_actions[agent_ndx]
        if action_last_index in REVEAL_KNOWLEDGE_ACTIONS:
            agent_observation[0] = self.owner == agent_ndx
            other_agents = self.all_agents[self.all_agents != agent_ndx]
            # Min value other than -1 among the other agents
            other_values = self.times_since_last_ownership[other_agents]
            agent_observation[1] = min(other_values) if other_values else -1
        assert (
            len(agent_observation) == RESOURCE_OBSERVATION_SIZE
        ), f"Invalid agent observation size: {len(agent_observation)}"
        return agent_observation

    def step(self, actions: np.ndarray[int]):
        assert (
            len(actions) == self.num_players
        ), "There must be as many actions as players"
        self.last_actions = actions
        new_owner = ownership_resolution(self.owner, actions)
        if any(np.isin(actions, CONTEST_RESOURCES_ACTIONS)):
            self.set_owner(new_owner)
        self.times_since_last_ownership[self.times_since_last_ownership != -1] += 1
        assert all(self.times_since_last_ownership >= -1) and all(
            self.times_since_last_ownership <= self.max_steps
        ), f"Invalid times since last ownership: {self.times_since_last_ownership}"

    def _step(self, actions: np.ndarray[int]):
        assert (
            len(actions) == self.num_players
        ), "There must be as many actions as players"
        self.last_actions = actions
        defender_action = actions[self.name_to_ndx[DEFENDER_NAME]]
        attacker_action = actions[self.name_to_ndx[ATTACKER_NAME]]
        if (
            defender_action in CONTEST_RESOURCES_ACTIONS
            and attacker_action in CONTEST_RESOURCES_ACTIONS
        ):
            self.set_owner(self.owner)
        elif (
            defender_action in CONTEST_RESOURCES_ACTIONS
            and attacker_action in NON_CONTEST_RESOURCES_ACTIONS
        ):
            self.set_owner(self.name_to_ndx[DEFENDER_NAME])
        elif (
            defender_action in NON_CONTEST_RESOURCES_ACTIONS
            and attacker_action in CONTEST_RESOURCES_ACTIONS
        ):
            self.set_owner(self.name_to_ndx[ATTACKER_NAME])
        elif (
            defender_action in NON_CONTEST_RESOURCES_ACTIONS
            and attacker_action in NON_CONTEST_RESOURCES_ACTIONS
        ):
            pass
        else:
            raise ValueError(f"Invalid actions: {actions}")
        self.times_since_last_ownership[self.times_since_last_ownership != -1] += 1

    def set_owner(self, owner: int):
        assert isinstance(owner, int), f"Owner must be an integer, got {type(owner)}"
        self.owner = owner
        self.times_since_last_ownership[owner] = 0

    def _get_starting_owner(self):
        # return np.random.randint(0, self.num_players)
        return self.starting_owner

    def _get_initial_times_since_last_ownership(self):
        return np.full(self.num_players, -1, dtype=int)

    def _get_init_last_actions(self):
        return np.full(self.num_players, ACTION_UNKNOWN, dtype=int)

    def get_gains(self) -> np.ndarray[float]:
        base_gain: float = 0.0
        gains = np.full(self.num_players, base_gain, dtype=np.float32)
        gains[self.owner] = self.gain
        return gains

    def get_costs(self) -> np.ndarray[float]:
        costs = np.full(self.num_players, np.nan, dtype=np.float32)
        for agent_ndx in range(self.num_players):
            action_ndx = self.last_actions[agent_ndx].item()
            costs[agent_ndx] = self.actions_to_costs[action_ndx]
        return costs

    def get_cost_for_agent(self, agent_ndx: int) -> float:
        assert agent_ndx in self.all_agents, f"Invalid agent index: {agent_ndx}"
        return self.actions_to_costs[self.last_actions[agent_ndx]]

    def reset(self):
        self.owner = self._get_starting_owner()
        self.times_since_last_ownership = self._get_initial_times_since_last_ownership()
        self.last_actions = self._get_init_last_actions()
