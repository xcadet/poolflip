from matplotlib.colors import to_rgba
from poolflip.utils import ACTION_UNKNOWN, ACTION_SLEEP, ACTION_FLIP, ACTION_CHECK, ACTION_SLOW_FLIP


# ACTIONS TO COLORS
ACTION_TO_COLORS: dict[int, str] = {
    ACTION_UNKNOWN: to_rgba("cyan", 1.0),
    ACTION_SLEEP: to_rgba("white", 1.0),
    ACTION_FLIP: to_rgba("red", 1.0),
    ACTION_CHECK: to_rgba("green", 1.0),
    ACTION_SLOW_FLIP: to_rgba("yellow", 1.0),
}
