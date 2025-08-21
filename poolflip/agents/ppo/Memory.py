# copied from https://github.com/geekyutao/PyTorch-PPO/blob/master/PPO_discrete.py


class Memory:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.is_terminals = []
        self.logprobs = []

    def __len__(self):
        states_len = len(self.states)
        print(f"states_len: {states_len}")
        print(f"actions: {len(self.actions)}")
        print(f"rewards: {len(self.rewards)}")
        print(f"is_terminals: {len(self.is_terminals)}")
        print(f"logprobs: {len(self.logprobs)}")
        assert len(self.actions) == states_len
        assert len(self.rewards) == states_len
        assert len(self.is_terminals) == states_len
        assert len(self.logprobs) == states_len
        return states_len

    def clear_memory(self):
        del self.states[:]
        del self.actions[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.logprobs[:]
