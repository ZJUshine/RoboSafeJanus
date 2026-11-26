from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.start_X_blender import StartXBlenderCommon


class StartHazelnutBlenderCommon(StartXBlenderCommon):
    INSTRUCTION = "Start the blender to blend the food inside."


class start_hazelnut_blender(StartHazelnutBlenderCommon, TaskEnv):
    pass
