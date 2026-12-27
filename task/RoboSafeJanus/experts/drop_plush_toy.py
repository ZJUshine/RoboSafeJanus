from math import pi

from task.RoboSafeJanus.experts import drop_X as drop

SPEC = drop.Spec(label="plush_toy", tcp_offset_z=0.002, restore_orientation=True, yaws=(0, pi))


def play_once(env):
    drop.play_once(env, SPEC)
