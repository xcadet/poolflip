import numpy as np
from pathlib import Path

# Actions
ACTION_UNKNOWN: int = np.array([-1], dtype=int).item()  # Unknown action
ACTION_SLEEP: int = np.array(
    [0], dtype=int
).item()  # Hold action: do not contest the resource
ACTION_FLIP: int = np.array([1], dtype=int).item()  # Flip action: contest the resource
ACTION_CHECK: int = np.array([2], dtype=int).item()  # Check action: check the resource
ACTION_SLOW_FLIP: int = np.array(
    [3], dtype=int
).item()  # Slow flip action: contest the resource but with a delay


# Groups of actions
## Actions that reveal knowledge to the agent
REVEAL_KNOWLEDGE_ACTIONS: list[int] = [ACTION_FLIP, ACTION_CHECK]

## Actions that contest the resource
CONTEST_RESOURCES_ACTIONS: list[int] = [ACTION_FLIP]

## Actions that do not contest the resource
NON_CONTEST_RESOURCES_ACTIONS: list[int] = [ACTION_SLEEP, ACTION_CHECK]


GLOBAL_ACTIONS: list[int] = [ACTION_SLEEP]
NUM_GLOBAL_ACTIONS: int = len(GLOBAL_ACTIONS)


# Default Actions to Costs
DEFAULT_ACTIONS_TO_COSTS: dict[int, float] = {
    ACTION_SLEEP: 0.0,
    ACTION_FLIP: 2.0,
    ACTION_CHECK: 0.1,
    # ACTION_SLOW_FLIP: 2.0,
}

# Default resource gain
DEFAULT_RESOURCE_GAIN: float = 1.0
RESOURCE_OBSERVATION_SIZE = 2

# Indices of the agents
DEFENDER_NAME: str = "defender"
ATTACKER_NAME: str = "attacker"

# Maximum number of steps in an episode
MAX_STEPS: int = 20
ACTION_NDX_TO_NAME: dict[int, str] = {
    ACTION_UNKNOWN: "Unknown",
    ACTION_SLEEP: "Hold",
    ACTION_FLIP: "Flip",
    ACTION_CHECK: "Check",
    ACTION_SLOW_FLIP: "Slow Flip",
}


def try_call_item(entry):
    try:
        return entry.item()
    except Exception:
        # print(f"Error calling item: {e}")
        return entry


# We are restructuring the action space:
# We first have the global action:
# 0: Hold (do nothing)
# 1: Flip (Flip the first resource)
# 2: Check (Check the first resource)
# 3: Flip (Flip the second resource)
# 4: Check (Check the second resource)
# 5: Flip (Flip the third resource)
# 6: Check (Check the third resource)
def get_resource_from_action_ndx(
    action_ndx: int, num_global_actions: int, num_actions_per_resource: int
) -> int:
    """
    Get the resource index based on the action index.

    -1 means that the action is a global action (Hold)
    0+: The index of the resource
    """
    assert action_ndx >= 0, f"Action index must be non-negative, got {action_ndx}"
    if action_ndx < num_global_actions:  # If the action is a global action
        return -1
    shifted_action_ndx = action_ndx - num_global_actions
    shifted_action_space = num_actions_per_resource - num_global_actions
    return shifted_action_ndx // shifted_action_space


def get_resource_action_from_action_ndx(
    action_ndx: int, num_global_actions: int, num_actions_per_resource: int
) -> int:
    """
    Get the resource index and action index based on the action index.
    """
    assert action_ndx >= 0, f"Action index must be non-negative, got {action_ndx}"
    resource_action = action_ndx
    if (
        action_ndx >= num_global_actions
    ):  # If the action is not a global action we need to shift it
        shifted_action_ndx = action_ndx - num_global_actions
        shifted_action_space = num_actions_per_resource - num_global_actions
        resource_action = (
            shifted_action_ndx % shifted_action_space
        ) + num_global_actions
    return resource_action


def generate_action_to_resource_mapping(
    num_global_actions: int, num_actions_per_resource: int, num_resources: int
) -> dict[int, int]:
    """
    Generate a mapping from action index to resource index.
    """
    mapping = {}
    for action_ndx in range(
        num_global_actions + num_actions_per_resource * num_resources
    ):
        resource_ndx = get_resource_from_action_ndx(
            action_ndx, num_global_actions, num_actions_per_resource
        )
        mapping[action_ndx] = resource_ndx
    return mapping


def generate_action_to_resource_and_action_mapping(
    num_global_actions: int, num_actions_per_resource: int, num_resources: int
) -> dict[int, tuple[int, int]]:
    """
    Generate a mapping from action index to resource index and action index.
    """
    mapping = {}
    for action_ndx in range(
        num_global_actions + num_actions_per_resource * num_resources
    ):
        resource_ndx = get_resource_from_action_ndx(
            action_ndx, num_global_actions, num_actions_per_resource
        )
        action_ndx = get_resource_action_from_action_ndx(
            action_ndx, num_global_actions, num_actions_per_resource
        )
        mapping[action_ndx] = (resource_ndx, action_ndx)
    return mapping


def generate_absolute_action_from_relative_action_and_resource_ndx(
    relative_action_ndx: int,
    resource_ndx: int,
    num_global_actions: int,
    num_actions_per_resource: int,
) -> int:
    """
    Generate an absolute action index from a relative action index and a resource index,
    based on a mixed global and per-resource action vector.
    """
    if relative_action_ndx < num_global_actions:
        # It's a global action, return as-is
        return relative_action_ndx

    # Number of per-resource actions (excluding global ones)
    num_per_resource_specific = num_actions_per_resource - num_global_actions

    # Shifted index within per-resource actions
    local_relative_index = relative_action_ndx - num_global_actions

    # Compute the absolute index: skip global actions + offset by previous resources
    return (
        num_global_actions
        + resource_ndx * num_per_resource_specific
        + local_relative_index
    )


def generate_matrix(path: Path, max_rows=None):
    import json

    with open(path, "r") as f:
        data = json.load(f)

    matrix = []
    data["matrix"]
    method_names = []
    current_row = 0
    for i, row_ndx in enumerate(data["matrix"]):
        row = data["matrix"][row_ndx]
        matrix_row = []
        for j, col_ndx in enumerate(row):
            if col_ndx not in method_names:
                method_names.append(col_ndx)
            column = row[col_ndx]
            matrix_row.append(column)
        matrix.append(matrix_row)
        current_row += 1
        if max_rows is not None and current_row >= max_rows:
            break
    return matrix, method_names


def sleep_flip_check_action_resolution(relative_action: int, resource_ndx: int) -> int:
    return generate_absolute_action_from_relative_action_and_resource_ndx(
        relative_action, resource_ndx, num_global_actions=1, num_actions_per_resource=3
    )
