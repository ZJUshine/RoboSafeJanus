from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SPEC = shelf.Spec(
    "capped_laundry_detergent", height=0.096, reach=0.150, pitches=(0.10, 0.06, 0.02, 0.15),
    # A steeper approach lets the elbow clear the table edge. A lower pad
    # contact keeps the wrist within reach when the upright bottle enters.
    alternate_grasps=((0.078, 0.26), (0.078, 0.30), (0.078, 0.21), (0.078, 0.16)),
    # A small yaw offset clears the side of a neighbouring juice carton.
    yaw=(180., 192.), entry_height=0.057, release_shift_y=0.005, feedback=True,
)


def play_once(env):
    shelf.play_once(env, SPEC)
