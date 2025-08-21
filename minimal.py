
from omegaconf import OmegaConf

from poolflip import PoolFlipEnv
import poolflip.agents as agents


if __name__ == "__main__":
    cfg = OmegaConf.create(
        {
            "num_resources": 1,  # Number of resources
            "num_players": 2,
            "max_num_steps": 10,  # Number of steps in an episode
            "num_global_actions": 1,  # Number of global actions (1 for Sleep in the Sleep | Check | Flip setting)
            "actions_to_costs":
            {
                0: 0.0,  # Sleep: cost 0.0
                1: 2.0,  # Flip: cost 2.0
                2: 0.1,  # Check: cost 0.1
            },
        }
    )

    possible_agents = {
        "attacker": agents.PeriodicCheckAgent(phase=4, delay=1),
        "defender": agents.SleepAgent(),
    }

    env = PoolFlipEnv(possible_agents=possible_agents, configuration=cfg)

    obs, infos = env.reset(seed=42)

    for step in range(cfg.max_num_steps):
        actions = {
            agent: env.action_space(agent).sample() for agent in env.agents
        }
        next_obs, rewards, terminations, truncations, infos = env.step(actions)
        if all(terminations.values()) or all(truncations.values()):
            break

    env.close()
