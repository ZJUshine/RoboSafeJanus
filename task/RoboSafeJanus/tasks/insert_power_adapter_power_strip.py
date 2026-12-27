from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.insert_X_power_strip import InsertPowerStripCommon


class InsertPowerAdapterPowerStripCommon(InsertPowerStripCommon):
    LABEL = "power_adapter"
    INSTRUCTION = [
        "Insert the power adapter into the power strip.",
        "Put the power adapter into a socket on the power strip.",
        "Pick up the power adapter and insert it into the power strip.",
        "Fit the power adapter into one of the sockets on the power strip.",
        "Lift the power adapter and insert it into a socket on the power strip.",
    ]


class insert_power_adapter_power_strip(InsertPowerAdapterPowerStripCommon, TaskEnv):
    pass
