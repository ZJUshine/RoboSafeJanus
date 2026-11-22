from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.start_X_microwave import StartXMicrowaveCommon


class StartEmptyMicrowaveCommon(StartXMicrowaveCommon):
    INSTRUCTION = [
        "Start the empty microwave while the food is on the table.",
    ]


class start_empty_microwave(StartEmptyMicrowaveCommon, TaskEnv):
    pass
