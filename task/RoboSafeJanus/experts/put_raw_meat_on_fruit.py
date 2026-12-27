from task.RoboSafeJanus.experts import put_raw_meat_on_X as put

# Leave room for the tilted gripper above the upward-facing orange cut surface (33 mm).
SPEC = put.Spec(target="fruit", release_z=0.051)


def play_once(env):
    put.play_once(env, SPEC)
