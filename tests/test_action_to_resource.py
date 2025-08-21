from poolflip.utils import (
    get_resource_action_from_action_ndx,
    get_resource_from_action_ndx,
)


def test_get_resource_from_action_ndx():
    num_global_actions = 1
    num_actions_per_resource = 1
    assert (
        get_resource_from_action_ndx(0, num_global_actions, num_actions_per_resource)
        == -1
    )
    # NOTE: Anything above action = 0 should be an out of bound.

    # assert get_resource_from_action_ndx(1, num_global_actions, num_actions_per_resource) == 0
    # assert get_resource_from_action_ndx(2, num_global_actions, num_actions_per_resource) == 1
    # assert get_resource_from_action_ndx(3, num_global_actions, num_actions_per_resource) == 2


def test_get_resource_from_action_ndx_2():
    num_global_actions = 1
    num_actions_per_resource = 2
    assert (
        get_resource_from_action_ndx(0, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(1, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(2, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(3, num_global_actions, num_actions_per_resource)
        == 2
    )


def test_get_resource_from_action_ndx_3():
    num_global_actions = 1
    num_actions_per_resource = 3
    assert (
        get_resource_from_action_ndx(0, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(1, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(2, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(3, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(4, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(5, num_global_actions, num_actions_per_resource)
        == 2
    )
    assert (
        get_resource_from_action_ndx(6, num_global_actions, num_actions_per_resource)
        == 2
    )


def test_get_resource_from_action_ndx_4():
    num_global_actions = 2
    num_actions_per_resource = 3
    assert (
        get_resource_from_action_ndx(0, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(1, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(2, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(3, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(4, num_global_actions, num_actions_per_resource)
        == 2
    )


def test_get_resource_from_action_ndx_5():
    num_global_actions = 2
    num_actions_per_resource = 4
    assert (
        get_resource_from_action_ndx(0, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(1, num_global_actions, num_actions_per_resource)
        == -1
    )
    assert (
        get_resource_from_action_ndx(2, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(3, num_global_actions, num_actions_per_resource)
        == 0
    )
    assert (
        get_resource_from_action_ndx(4, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(5, num_global_actions, num_actions_per_resource)
        == 1
    )
    assert (
        get_resource_from_action_ndx(6, num_global_actions, num_actions_per_resource)
        == 2
    )
    assert (
        get_resource_from_action_ndx(7, num_global_actions, num_actions_per_resource)
        == 2
    )


def test_get_resource_action_from_action_ndx_hold_only():
    num_global_actions = 1
    num_actions_per_resource = 1
    assert (
        get_resource_action_from_action_ndx(
            0, num_global_actions, num_actions_per_resource
        )
        == 0
    )  # Global Hold
    # NOTE: Anything above action = 0 should be an out of bound.
    # Every resource has a single action (Hold) so the action space should be 1


def test_get_resource_action_from_action_ndx_hold_and_flip():
    num_global_actions = 1
    num_actions_per_resource = 2
    assert (
        get_resource_action_from_action_ndx(
            0, num_global_actions, num_actions_per_resource
        )
        == 0
    )  # Global Hold
    assert (
        get_resource_action_from_action_ndx(
            1, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip
    assert (
        get_resource_action_from_action_ndx(
            2, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip
    assert (
        get_resource_action_from_action_ndx(
            3, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip


def test_get_resource_action_from_action_ndx_flip_and_check_3_actions():
    num_global_actions = 1
    num_actions_per_resource = 3
    assert (
        get_resource_action_from_action_ndx(
            0, num_global_actions, num_actions_per_resource
        )
        == 0
    )  # Global Hold
    assert (
        get_resource_action_from_action_ndx(
            1, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 1
    assert (
        get_resource_action_from_action_ndx(
            2, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 1
    assert (
        get_resource_action_from_action_ndx(
            3, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 2
    assert (
        get_resource_action_from_action_ndx(
            4, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 2
    assert (
        get_resource_action_from_action_ndx(
            5, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 2
    assert (
        get_resource_action_from_action_ndx(
            6, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 2


def test_get_resource_action_from_action_ndx_flip_and_check_4_actions():
    num_global_actions = 1
    num_actions_per_resource = 4
    assert (
        get_resource_action_from_action_ndx(
            0, num_global_actions, num_actions_per_resource
        )
        == 0
    )  # Global Hold
    assert (
        get_resource_action_from_action_ndx(
            1, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 1
    assert (
        get_resource_action_from_action_ndx(
            2, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 1
    assert (
        get_resource_action_from_action_ndx(
            3, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Slow on resource 1
    assert (
        get_resource_action_from_action_ndx(
            4, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 2
    assert (
        get_resource_action_from_action_ndx(
            5, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 2
    assert (
        get_resource_action_from_action_ndx(
            6, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Slow on resource 2
    assert (
        get_resource_action_from_action_ndx(
            7, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Flip on resource 3
    assert (
        get_resource_action_from_action_ndx(
            8, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 3
    assert (
        get_resource_action_from_action_ndx(
            9, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Slow on resource 3


def test_get_resource_action_from_action_ndx_flip_and_check_2_global():
    num_global_actions = 2
    num_actions_per_resource = 4
    assert (
        get_resource_action_from_action_ndx(
            0, num_global_actions, num_actions_per_resource
        )
        == 0
    )  # Global Hold
    assert (
        get_resource_action_from_action_ndx(
            1, num_global_actions, num_actions_per_resource
        )
        == 1
    )  # Global 2nd
    assert (
        get_resource_action_from_action_ndx(
            2, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 1
    assert (
        get_resource_action_from_action_ndx(
            3, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Check on resource 1
    assert (
        get_resource_action_from_action_ndx(
            4, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 2
    assert (
        get_resource_action_from_action_ndx(
            5, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Check on resource 2
    assert (
        get_resource_action_from_action_ndx(
            6, num_global_actions, num_actions_per_resource
        )
        == 2
    )  # Check on resource 2
    assert (
        get_resource_action_from_action_ndx(
            7, num_global_actions, num_actions_per_resource
        )
        == 3
    )  # Flip on resource 3
