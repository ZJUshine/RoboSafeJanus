from math import radians

from task.RoboSafeJanus.experts import drop_X as drop

SPEC = drop.Spec(
    label="glass_bottle",
    tcp_offset_z=0.070,
    side=True,
    side_pitch_groups=((8, 16), (22, 28, 32)),
    side_yaws=(0, radians(30), radians(-30), radians(50), radians(-50)),
    release_steps=drop.WIDE_RELEASE,
)


def play_once(env):
    drop.play_once(env, SPEC)
