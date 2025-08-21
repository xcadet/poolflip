# copied from https://github.com/geekyutao/PyTorch-PPO/blob/master/PPO_discrete.py
# only changes involve keeping track of decoys, adding scanning states, and reduction of action space

from pathlib import Path

import torch
import torch.nn as nn

from poolflip.agents.Agent import Agent as BaseAgent
from poolflip.agents.ppo.ObservationWrapper import (
    PartialKnowledgeObservationWrapper,
)

from .ActorCritic import ActorCritic
from .Memory import Memory

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class PPOAgent(BaseAgent):
    def __init__(
        self,
        input_dims: int,
        action_space: list[int],
        num_resources: int,
        num_agents: int,
        max_memory: int,
        lr: float = 0.001,
        betas: list[float] = [0.9, 0.990],
        gamma: float = 0.99,
        K_epochs: int = 4,
        eps_clip: float = 0.2,
        checkpoint_path: Path | None = None,
        deterministic: bool = False,
        trainable: bool = True,
        time_step_update: int = 10000,
        deterministic_eval: bool = False,
    ):
        self.observation_wrapper = PartialKnowledgeObservationWrapper(
            num_resources=num_resources, num_agents=num_agents, max_memory=max_memory
        )
        print(
            "Overrinding input_dims to ",
            self.observation_wrapper.observation_space_size,
        )
        self.input_dims = self.observation_wrapper.observation_space_size
        self.action_space = action_space
        self.num_resources = num_resources
        self.num_agents = num_agents
        self.max_memory = max_memory
        self.lr = lr
        self.betas = betas
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.checkpoint_path = checkpoint_path
        self.deterministic = deterministic
        self.trainable = trainable

        # Training variables
        # We assume that the game is 100 steps
        # The we update every k episode
        self.time_step_update = time_step_update
        self.time_step_until_update = self.time_step_update
        self.deterministic_eval = deterministic_eval

        # initialise
        self.set_initial_values(action_space=action_space)

    def get_action(self, observation, action_space=None):
        state = torch.FloatTensor(
            self.observation_wrapper.observation(observation).reshape(1, -1)
        ).to(device)
        action = self.old_policy.act(
            state, self.memory, deterministic=self.deterministic
        )
        action_ = self.action_space[action]

        return action_

    def store(self, reward, done):
        self.memory.rewards.append(reward)
        self.memory.is_terminals.append(done)
        self.time_step_until_update -= 1
        if self.time_step_until_update <= 0 and self.trainable:
            print("Training")
            self.train()
            self.clear_memory()
            self.time_step_until_update = self.time_step_update

    def reset(self):
        self.observation_wrapper.reset()
        # self.save()

    def clear_memory(self):
        self.memory.clear_memory()

    def train(self):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(
            reversed(self.memory.rewards), reversed(self.memory.is_terminals)
        ):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + self.gamma * discounted_reward
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        old_states = torch.squeeze(torch.stack(self.memory.states).to(device)).detach()
        old_actions = torch.squeeze(
            torch.stack(self.memory.actions).to(device)
        ).detach()
        old_logprobs = (
            torch.squeeze(torch.stack(self.memory.logprobs)).to(device).detach()
        )

        loss_per_epoch = []

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(
                old_states, old_actions
            )

            ratios = torch.exp(logprobs - old_logprobs.detach())

            advantages = rewards - state_values.detach()

            surr1 = ratios * advantages
            surr2 = (
                torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            )
            actor_loss = -torch.min(surr1, surr2)

            critic_loss = (
                0.5 * self.MSE_loss(rewards, state_values) - 0.01 * dist_entropy
            )

            loss = actor_loss + critic_loss

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            loss_per_epoch.append(loss.mean().item())
        self.old_policy.load_state_dict(self.policy.state_dict())
        # print(f"Loss per epoch: {np.mean(loss_per_epoch)}")

    def set_initial_values(self, action_space, observation=None):
        self.memory = Memory()
        self.num_actions = len(action_space)

        self.policy = ActorCritic(self.input_dims, self.num_actions).to(device)
        if self.checkpoint_path is not None:
            self.restore_from_path(self.checkpoint_path)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.lr, betas=self.betas
        )

        self.old_policy = ActorCritic(self.input_dims, self.num_actions).to(device)
        self.old_policy.load_state_dict(self.policy.state_dict())

        self.MSE_loss = nn.MSELoss()

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)

    def restore_from_path(self, path: Path):
        pretrained_model = torch.load(path, map_location=lambda storage, loc: storage)
        self.policy.load_state_dict(pretrained_model)
        print("=" * 80)
        print("[DBG] Restored from path: ", path)
        print("=" * 80)
        self.checkpoint_path = path

    def __repr__(self):
        return f"PPOAgent(checkpoint_path={self.checkpoint_path}, deterministic={self.deterministic}, trainable={self.trainable})"

    def set_trainable(self, trainable: bool):
        super().set_trainable(trainable)
        self.deterministic = self.deterministic_eval
