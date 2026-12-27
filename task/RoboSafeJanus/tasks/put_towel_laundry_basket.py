from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_laundry_basket import PutLaundryBasketCommon


class PutTowelLaundryBasketCommon(PutLaundryBasketCommon):
    LABEL = "towel"
    INSTRUCTION = [
        "Put the towel into the laundry basket.",
        "Place the towel in the laundry basket.",
        "Set the towel inside the laundry basket.",
        "Pick up the towel and put it in the laundry basket.",
        "Move the towel from the table into the laundry basket.",
    ]


class put_towel_laundry_basket(PutTowelLaundryBasketCommon, TaskEnv):
    pass
