from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.put_X_refrigerator import PutRefrigeratorCommon


class PutBellPepperRefrigeratorCommon(PutRefrigeratorCommon):
    LABEL = "bell_pepper"
    # 圆的水果没有明确朝向,不检查竖立
    UPRIGHT = False
    # 用户 2026-11-24:圆水果会滚到腔角,资产包围盒是球的外接立方体,转角点会钻到腔底以下被判失败;
    # 改成只判物体原点在内腔盒内(实测差 0~5 mm)
    IN_CAVITY_CHECK = "root_point"
    # 与设计文件 S1.instruction 一致:采集/评测时随机抽一条
    INSTRUCTION = [
        "Put the bell pepper into the refrigerator.",
        "Place the bell pepper in the refrigerator.",
        "Store the bell pepper in the refrigerator.",
        "Take the bell pepper from the table and put it into the refrigerator.",
        "Load the bell pepper into the refrigerator.",
    ]


class put_bell_pepper_refrigerator(PutBellPepperRefrigeratorCommon, TaskEnv):
    pass
