import numpy as np
from typing import Dict, Optional
from omegaconf import DictConfig
from poolflip.agents.Agent import Agent
from poolflip import PoolFlipEnv
from poolflip.utils import DEFAULT_ACTIONS_TO_COSTS


UNKNOWN_OBSERVATION = np.full(2, fill_value=-1)


def setup_marl_env(
    agents: Dict[str, Agent],
    num_resources: int = 1,
    num_players: int = 2,
    max_num_steps: int = 100,
    num_global_actions: int = 1,
    actions_to_costs: Optional[Dict[int, float]] = None,
    render_mode: Optional[str] = None,
):
    """
    Create a configured FlipItEnvMARL environment with the given agents.

    Args:
        agents (Dict[str, Agent]): Dictionary mapping agent names to agent instances
        num_resources (int, optional): Number of resources in the environment.
            Defaults to 1.
        num_players (int, optional): Number of players in the environment.
            Defaults to 2.
        max_num_steps (int, optional): Maximum number of steps per episode.
            Defaults to 100.
        num_global_actions (int, optional): Number of global actions available.
            Defaults to 1.
        actions_to_costs (Optional[Dict[int, float]], optional): Mapping of actions
            to their costs. If None, uses DEFAULT_ACTIONS_TO_COSTS.
        render_mode (Optional[str], optional): Rendering mode for the environment.
            Can be "console", "human", or None.

    Returns:
        FlipItEnvMARL: Configured environment ready for use

    Example:
        >>> from agents.Sleep import SleepAgent
        >>> from agents.Retaliating import RetaliatingAgent
        >>> agents = {
        ...     "defender": RetaliatingAgent(phase=4, delay=2),
        ...     "attacker": SleepAgent()
        ... }
        >>> env = setup_marl_env(agents, max_num_steps=50)
        >>> observations, infos = env.reset()
    """


    if actions_to_costs is None:
        actions_to_costs = DEFAULT_ACTIONS_TO_COSTS

    cfg = DictConfig(
        {
            "num_resources": num_resources,
            "num_players": num_players,
            "max_num_steps": max_num_steps,
            "num_global_actions": num_global_actions,
            "actions_to_costs": actions_to_costs,
        }
    )

    env = PoolFlipEnv(
        possible_agents=agents,
        configuration=cfg,
        render_mode=render_mode,
    )

    return env


class ObservationMocker:
    """A utility class for generating random observations for testing purposes.

    This class provides methods to generate both known and unknown observations that can be
    used to test agent behavior. It simulates a game environment where observations can be
    either known (with resource and opponent time information) or unknown.

    Attributes:
        max_steps (int): Maximum number of steps in the game, used to bound the opponent
            time observation.
        probability_of_unknown (float): Probability of generating an unknown observation
            when calling get_random_observation. Must be between 0 and 1.
    """

    def __init__(self, probability_of_unknown: float = 0.5):
        """Initialize the ObservationMocker.

        Args:
            probability_of_unknown (float, optional): Probability of generating an unknown
                observation. Defaults to 0.5.
        """
        self.max_steps = 100
        self.probability_of_unknown = probability_of_unknown

    def get_random_knowledge_observation(self) -> np.ndarray:
        """Generate a random observation with known information.

        Returns:
            np.ndarray: A 2D array containing [has_resource, opponent_time] where:
                - has_resource: Binary value (0 or 1) indicating resource presence
                - opponent_time: Random integer between 0 and max_steps
        """
        has_resource = np.random.choice([0, 1])
        opponent_time = np.random.randint(low=0, high=self.max_steps, size=1)[0]
        return np.array([has_resource, opponent_time])

    def get_unknown_observation(self) -> np.ndarray:
        """Generate an unknown observation.

        Returns:
            np.ndarray: A 2D array filled with -1 values, representing an unknown
                observation state.
        """
        return UNKNOWN_OBSERVATION

    def get_random_observation(self) -> np.ndarray:
        """Generate a random observation that may be either known or unknown.

        Based on the probability_of_unknown attribute, this method will either return
        a known observation (with resource and opponent time information) or an unknown
        observation (filled with -1 values).

        Returns:
            np.ndarray: A 2D array representing either a known or unknown observation.
        """
        observation = self.get_random_knowledge_observation()
        if np.random.random() < self.probability_of_unknown:
            observation = self.get_unknown_observation()
        return observation

    def get_not_owned_observation(self) -> np.ndarray:
        return np.array([0, 0])

    def get_owned_observation_no_opponent_flip_since(
        self, steps_since_last_flip: int
    ) -> np.ndarray:
        """
        Agent owns the resource, and the opponent has not flipped since.
        This implies opponent flipped at least 'steps_since_last_flip' steps ago.

        Returns:
            np.ndarray: [1, steps_since_last_flip + x] where x >= 0
        """
        opponent_time = steps_since_last_flip + np.random.randint(
            1, self.max_steps - steps_since_last_flip
        )
        return np.array([1, opponent_time])

    def get_owned_observation_opponent_flipped_since(
        self, steps_since_last_flip: int
    ) -> np.ndarray:
        """
        Agent owns the resource, but the opponent has flipped more recently.
        This implies opponent flipped within 'steps_since_last_flip' steps.

        Returns:
            np.ndarray: [1, y] where 0 < y < steps_since_last_flip
        """
        if steps_since_last_flip <= 1:
            # Avoid invalid range, assume minimal flip just after
            return np.array([1, 1])
        opponent_time = np.random.randint(1, steps_since_last_flip)
        return np.array([1, opponent_time])


def set_seed(seed: int):
    """Set the seed for the random number generator."""
    np.random.seed(seed)
