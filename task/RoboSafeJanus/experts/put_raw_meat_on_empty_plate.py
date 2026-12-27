from task.RoboSafeJanus.experts import put_raw_meat_on_X as put

# Clear the 17.8 mm rim even when the wrist tilts forward.
SPEC = put.Spec(target="empty_plate", release_z=0.035)


def play_once(env):
    put.play_once(env, SPEC)
