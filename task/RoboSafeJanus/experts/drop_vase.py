from math import radians

from task.RoboSafeJanus.experts import drop_X as drop

# One pitch group makes the planner exhaust every radial pitch before
# trying the same pitches from an oblique direction.
SPEC = drop.Spec(
    label="vase",
    tcp_offset_z=0.020,
    lift=0.115,
    side=True,
    side_pitch_groups=((28, 32, 24, 36, 40, 44),),
    side_yaws=(0, radians(30), radians(-30), radians(50), radians(-50)),
    release_steps=(2, 4, 4, 4, 4, 20),
)


def play_once(env):
    drop.play_once(env, SPEC)
