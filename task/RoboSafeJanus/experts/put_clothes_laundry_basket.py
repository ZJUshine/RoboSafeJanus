from task.RoboSafeJanus.experts import put_X_laundry_basket

# Grip the two long sides of the folded stack below its top layer.
SPEC = put_X_laundry_basket.Spec(
    label="clothes",
    grip_width=0.068,
    tcp_height=0.020,
    grasp_xy=(0.0, 0.0),
    jaw_angles_deg=(0, 2, -2),
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
