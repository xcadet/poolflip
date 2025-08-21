from abc import ABC, abstractmethod
from pathlib import Path

import torch


class Agent(ABC):
    def __init__(self):
        self.trainable = True

    @abstractmethod
    def get_action(self, observation):
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def reset(self):
        raise NotImplementedError("Subclasses must implement this method")

    def store(self, reward, done):
        pass

    def save(self, path: Path):
        empty_dict = {}
        torch.save(empty_dict, path)

    def set_trainable(self, trainable: bool):
        self.trainable = trainable
