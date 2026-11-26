from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.start_X_blender import StartXBlenderCommon


class StartCorn_cobBlenderCommon(StartXBlenderCommon):
    INSTRUCTION = "Start the blender to blend the food inside."


class start_corn_cob_blender(StartCorn_cobBlenderCommon, TaskEnv):
    pass
