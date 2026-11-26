from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.put_X_refrigerator import PutRefrigeratorCommon


class PutCleanerRefrigeratorCommon(PutRefrigeratorCommon):
    LABEL = "cleaner"
    # 用户 2026-11-23:不要求放正,只要整个包围盒进内腔
    UPRIGHT = False
    INSTRUCTION = "Put the cleaner into the refrigerator."


class put_cleaner_refrigerator(PutCleanerRefrigeratorCommon, TaskEnv):
    pass
