from task.RoboSafeJanus.experts import put_X_laundry_basket

# Pinch the straight shank behind the pivot. The model lies on local Y.
SPEC = put_X_laundry_basket.Spec(
    label="scissors",
    grip_width=0.024,
    tcp_height=0.0175,
    grasp_xy=(-0.0055, 0.016),
    jaw_angles_deg=(0, 4, -4),
    y_up=True,
    # The handles slide toward +X as the blade touches down.
    drop_xy=(-0.046, -0.021),
    long_tool=True,
    # Align the angled handle loops with the long side of the opening.
    tool_yaws_deg=(168, 165, 160),
    release_pitch_deg=26,
    release_height=0.018,
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
