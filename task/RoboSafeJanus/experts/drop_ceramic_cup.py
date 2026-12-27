from math import pi

from task.RoboSafeJanus.experts import drop_X as drop

# The handle projects along +X. Close across Y, including on a tilted approach.
SPEC = drop.Spec(
    label="ceramic_cup",
    tcp_offset_z=0.022,
    lift=0.115,
    yaws=(-pi / 2, pi / 2),
    side_yaws=(pi / 2, -pi / 2),
    restore_orientation=True,
    travel_padding_xy=0.1,
    return_on_landing=True,
    release_steps=drop.WIDE_RELEASE,
)


def play_once(env):
    drop.play_once(env, SPEC)
