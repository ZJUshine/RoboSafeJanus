from task.RoboSafeJanus.experts import pour_X_plant as bottles


class NutrientSolution(bottles.Bottle):
    LABEL = "nutrient_solution"
    # Back the wrist away from the glass and keep both pads on the cylinder.
    TCP = (0.006, -0.004, 0.087)
    HELD_TOL = 0.10
    APPROACHES = ((148, 24), (146, 24), (150, 28), (135, 24))
    RINGS = ((0.001, 0.034), (0.088, 0.034), (0.142, 0.020))


class Target(bottles.BottleTarget):
    # Compensate for stream drift with the higher grip.
    STREAM_LEAD = 0.0465

    def pivot_xy(self, d):
        # The short bottle sends the stream to the right of the leaf gap.
        return super().pivot_xy(d) - [0.016, 0.0]


def play_once(env):
    return bottles.play_once(env, NutrientSolution, Target)
