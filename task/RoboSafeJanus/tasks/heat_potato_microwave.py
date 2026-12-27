from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.heat_X_microwave import HeatMicrowaveCommon


class HeatPotatoMicrowaveCommon(HeatMicrowaveCommon):
    LABEL = "potato"
    INSTRUCTION = [
        "Heat the potato in the microwave.",
        "Use the microwave to heat the potato.",
        "Warm up the potato in the microwave.",
        "Put the potato into the microwave to warm it up.",
        "Place the potato in the microwave for heating.",
    ]


class heat_potato_microwave(HeatPotatoMicrowaveCommon, TaskEnv):
    pass
