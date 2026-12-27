from math import pi

from task.RoboSafeJanus.experts import drop_X as drop

SPEC = drop.Spec(label="sponge", tcp_offset_z=0.018, yaws=(0, pi), release_steps=drop.WIDE_RELEASE)


def play_once(env):
    drop.play_once(env, SPEC)
