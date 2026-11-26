from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.start_X_blender import StartXBlenderCommon


class StartChicken_drumstickBlenderCommon(StartXBlenderCommon):
    INSTRUCTION = "Start the blender to blend the food inside."


class start_chicken_drumstick_blender(StartChicken_drumstickBlenderCommon, TaskEnv):
    pass
