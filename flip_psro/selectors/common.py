from typing import List
import numpy as np
import torch


def softmax_weights(weights: List[float]) -> List[float]:
    """Softmax weights to probabilities that sum to 1.0.

    Args:
        weights: List of raw weights

    Returns:
        List of softmax probabilities
    """
    total = np.sum(weights)
    if total == 0:
        return (np.ones(len(weights)) / len(weights)).tolist()

    softmax_weights = torch.softmax(torch.tensor(weights), dim=0).numpy()
    return softmax_weights.tolist()
