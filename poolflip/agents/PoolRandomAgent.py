import random
from typing import Any, List

from poolflip.agents.Agent import Agent


class PoolRandomAgent(Agent):
    def __init__(
        self, possible_agents: List[Agent], probabilities: List[float] | None = None
    ):
        self.possible_agents = possible_agents
        self.probabilities = probabilities
        self.current_agent = self.draw_agent()

    def get_action(self, observation: Any) -> Any:
        return self.current_agent.get_action(observation)

    def reset(self):
        self.current_agent = self.draw_agent()
        self.current_agent.reset()
        print(f"Current agent: {self.current_agent}")

    def draw_agent(self):
        if self.probabilities is None:
            return random.choice(self.possible_agents)
        else:
            return random.choices(
                self.possible_agents, weights=self.probabilities, k=1
            )[0]

    def __repr__(self):
        return f"PoolRandomAgent({self.possible_agents}) [{len(self.possible_agents)}]"
