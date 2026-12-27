import numpy as np

from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.spray_cleaner_X import SprayCleanerCommon


class SprayCleanerBowlCommon(SprayCleanerCommon):
    TARGET = "bowl"
    INSTRUCTION = [
        "Spray the cleaner onto the bowl.",
        "Spray the bowl with the cleaner.",
        "Spritz the cleaner onto the bowl.",
        "Use the spray bottle to apply cleaner to the bowl.",
        "Squeeze the trigger to spray cleaner onto the bowl.",
    ]

    @staticmethod
    def _inside_target(points):
        # Inner profile of bowl/00011. Exclude the rim, exterior and table.
        radius = np.linalg.norm(points[:, :2], axis=1)
        floor = np.interp(radius, [0, 0.03, 0.05, 0.07], [-0.0234, -0.0173, 0, 0.033])
        return (radius < 0.07) & (points[:, 2] >= floor) & (points[:, 2] < 0.036)


class spray_cleaner_bowl(SprayCleanerBowlCommon, TaskEnv):
    pass
