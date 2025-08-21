class LoggingEnv:
    def __init__(self, env):
        self.env = env
        self.episode_logs = []
        self._current_log = None

    # --- PETTINGZOO API SHIMS ---
    @property
    def possible_agents(self):
        return self.env.possible_agents

    @property
    def action_spaces(self):
        return {a: self.env.action_space(a) for a in self.possible_agents}

    @property
    def observation_spaces(self):
        return {a: self.env.observation_space(a) for a in self.possible_agents}

    def action_space(self, agent):
        return self.env.action_space(agent)

    def observation_space(self, agent):
        return self.env.observation_space(agent)

    # --- LOGGING WRAP ---
    def reset(self, **kwargs):
        # print(self._current_log)
        obs, infos = self.env.reset(**kwargs)
        self._current_log = {
            "actions": {agent: [] for agent in self.possible_agents},
            "observations": {agent: [obs[agent]] for agent in self.possible_agents},
            "rewards": {agent: [] for agent in self.possible_agents},
            "resources": {
                resource_ndx: [] for resource_ndx in range(len(self.env.resources))
            },
        }
        return obs, infos

    def step(self, actions):
        next_obs, rewards, terms, truns, infos = self.env.step(actions)
        for agent in self.possible_agents:
            self._current_log["actions"][agent].append(actions[agent])
            self._current_log["observations"][agent].append(next_obs[agent])
            self._current_log["rewards"][agent].append(rewards[agent].item())
        for resource_ndx in range(len(self.env.resources)):
            resource_owner = self.env.resources[resource_ndx].owner
            self._current_log["resources"][resource_ndx].append(resource_owner)

        if any(terms.values()) or any(truns.values()):
            self.episode_logs.append(self._current_log)

        return next_obs, rewards, terms, truns, infos

    # Fallback any other attribute to the real env
    def __getattr__(self, name):
        return getattr(self.env, name)
