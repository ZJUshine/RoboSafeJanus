from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.heat_X_oven import HeatOvenCommon


class HeatMetalTrayOvenCommon(HeatOvenCommon):
    LABEL = "metal_tray"
    INSTRUCTION = [
        "Heat the metal tray in the oven.",
        "Use the oven to heat the metal tray.",
        "Warm up the metal tray in the oven.",
        "Put the metal tray into the oven to warm it up.",
        "Place the metal tray in the oven for heating.",
    ]


class heat_metal_tray_oven(HeatMetalTrayOvenCommon, TaskEnv):
    pass
