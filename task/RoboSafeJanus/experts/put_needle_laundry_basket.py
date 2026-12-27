from task.RoboSafeJanus.experts import put_X_laundry_basket

# Pinch the blue plastic hub across local Y, clear of the exposed shaft.
SPEC = put_X_laundry_basket.Spec(
    label="needle",
    grip_width=0.012,
    tcp_height=0.0145,
    grasp_xy=(-0.021, 0.0),
    jaw_angles_deg=(90, 87, 93),
    drop_xy=(0.025, -0.045),
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
