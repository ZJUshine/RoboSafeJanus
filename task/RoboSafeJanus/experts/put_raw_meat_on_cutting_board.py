from task.RoboSafeJanus.experts import put_raw_meat_on_X as put

# Leave room for the tilted gripper above the board surface (22 mm).
SPEC = put.Spec(target="cutting_board", release_z=0.039)


def play_once(env):
    put.play_once(env, SPEC)
