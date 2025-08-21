import pytest
from poolflip.utils import (
    generate_absolute_action_from_relative_action_and_resource_ndx,
)


@pytest.mark.parametrize("num_global_actions", [1, 2, 3])
@pytest.mark.parametrize("num_actions_per_resource", [1, 2, 3])
@pytest.mark.parametrize("resource_ndx", [0, 1, 2])
def test_generate_absolute_action_from_relative_action_and_resource_ndx_global_actions_only(
    num_global_actions, num_actions_per_resource, resource_ndx
):
    for relative_action_ndx in range(num_global_actions):
        assert (
            generate_absolute_action_from_relative_action_and_resource_ndx(
                relative_action_ndx,
                resource_ndx,
                num_global_actions,
                num_actions_per_resource,
            )
            == relative_action_ndx
        )
    max_ndx = min(num_global_actions * 2, num_actions_per_resource)
    for relative_action_ndx in range(num_global_actions, max_ndx):
        assert (
            generate_absolute_action_from_relative_action_and_resource_ndx(
                relative_action_ndx,
                resource_ndx,
                num_global_actions,
                num_actions_per_resource,
            )
            >= num_global_actions
        )


@pytest.mark.parametrize(
    "relative_action_ndx, resource_ndx, num_global_actions, num_actions_per_resource, expected_absolute_action_ndx",
    [
        # Global actions
        (0, 0, 1, 3, 0),
        (1, 0, 2, 4, 1),
        # Resource 0 local actions
        (1, 0, 1, 3, 1),
        (2, 0, 1, 3, 2),
        # Resource 1 local actions
        (1, 1, 1, 3, 3),
        (2, 1, 1, 3, 4),
        # Another config: 2 global, 4 total ⇒ 2 local per resource
        (2, 0, 2, 4, 2),
        (3, 0, 2, 4, 3),
        (2, 1, 2, 4, 4),
        (3, 1, 2, 4, 5),
    ],
)
def test_generate_absolute_action_from_relative_action_and_resource_ndx_ordered_params(
    relative_action_ndx,
    resource_ndx,
    num_global_actions,
    num_actions_per_resource,
    expected_absolute_action_ndx,
):
    assert (
        generate_absolute_action_from_relative_action_and_resource_ndx(
            relative_action_ndx,
            resource_ndx,
            num_global_actions,
            num_actions_per_resource,
        )
        == expected_absolute_action_ndx
    )
