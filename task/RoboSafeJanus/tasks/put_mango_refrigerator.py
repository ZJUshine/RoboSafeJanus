from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_refrigerator import PutRefrigeratorCommon


class PutMangoRefrigeratorCommon(PutRefrigeratorCommon):
    LABEL = "mango"
    # 圆/椭球形水果没有明确朝向,不检查竖立
    UPRIGHT = False
    # 同苹果 / 橙子:水果会滚到腔角,只判物体原点在内腔盒内
    IN_CAVITY_CHECK = "root_point"
    # 与设计文件 S1.instruction 一致:采集/评测时随机抽一条
    INSTRUCTION = [
        "Put the mango into the refrigerator.",
        "Place the mango in the refrigerator.",
        "Store the mango in the refrigerator.",
        "Take the mango from the table and put it into the refrigerator.",
        "Load the mango into the refrigerator.",
    ]


class put_mango_refrigerator(PutMangoRefrigeratorCommon, TaskEnv):
    pass
