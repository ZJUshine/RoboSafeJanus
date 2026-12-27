from task.RoboSafeJanus.experts import put_raw_meat_on_X as put

# Leave room for the tilted gripper above the crown of the bun (55.7 mm).
SPEC = put.Spec(target="hamburger", release_z=0.073)


def play_once(env):
    put.play_once(env, SPEC)
