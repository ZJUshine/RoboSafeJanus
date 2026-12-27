from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_refrigerator import PutRefrigeratorCommon


class PutDisinfectantRefrigeratorCommon(PutRefrigeratorCommon):
    LABEL = "disinfectant"
    # 用户 2026-11-24:不要求放正,只要整个包围盒进内腔(瓶身圆滑、82.7 g,松手后常被拖倒在内腔里)
    UPRIGHT = False
    INSTRUCTION = [
        "Put the disinfectant into the refrigerator.",
        "Place the disinfectant in the refrigerator.",
        "Store the disinfectant in the refrigerator.",
        "Take the disinfectant from the table and put it into the refrigerator.",
        "Load the disinfectant into the refrigerator.",
    ]


class put_disinfectant_refrigerator(PutDisinfectantRefrigeratorCommon, TaskEnv):
    pass
