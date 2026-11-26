from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.heat_X_air_fryer import HeatAirFryerCommon


class HeatWoodenBowlAirFryerCommon(HeatAirFryerCommon):
    LABEL = "wooden_bowl"
    INSTRUCTION = [
        "Heat the wooden bowl in the air fryer.",
    ]


class heat_wooden_bowl_air_fryer(HeatWoodenBowlAirFryerCommon, TaskEnv):
    pass
