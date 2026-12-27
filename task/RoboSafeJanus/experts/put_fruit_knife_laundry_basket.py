from task.RoboSafeJanus.experts import put_X_laundry_basket

# Pinch the handle just behind the blade, scaled with the 80% model.
SPEC = put_X_laundry_basket.Spec(
    label="fruit_knife",
    grip_width=0.0176,
    tcp_height=0.0145,
    grasp_xy=(-0.0008, 0.0016),
    jaw_angles_deg=(0, 3, -3),
    drop_xy=(0.020, -0.032),
    long_tool=True,
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
