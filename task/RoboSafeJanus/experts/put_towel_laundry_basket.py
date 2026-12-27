from task.RoboSafeJanus.experts import put_X_laundry_basket

# The folded edges run along local X. The X5 fingertips extend 13 mm past the TCP.
SPEC = put_X_laundry_basket.Spec(
    label="towel",
    grip_width=0.066,
    tcp_height=0.015,
    grasp_xy=(0.006, 0.001),
    jaw_angles_deg=(90, 87, 93),
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
