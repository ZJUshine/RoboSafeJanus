from task.RoboSafeJanus.experts import put_X_laundry_basket

# Span both socks together across the straight section, clear of the heels.
SPEC = put_X_laundry_basket.Spec(
    label="socks",
    grip_width=0.062,
    tcp_height=0.022,
    grasp_xy=(0.0, 0.005),
    jaw_angles_deg=(0, 2, -2),
    # Keep the cuffs and heels level along the basket's long side so the
    # pair lands together instead of tumbling heel-first into the wall.
    long_tool=True,
    tool_yaws_deg=(168, 165, 160),
    # The pair rolls about 6 cm toward -X as the lower finger opens.
    drop_xy=(0.049, -0.022),
    release_pitch_deg=30,
    release_height=0.045,  # Leave room for the lower finger above the near rim.
)


def play_once(env):
    put_X_laundry_basket.play_once(env, SPEC)
