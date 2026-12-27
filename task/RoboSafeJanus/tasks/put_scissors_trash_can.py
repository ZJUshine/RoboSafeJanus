from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_trash_can import PutTrashCanCommon


class PutScissorsTrashCanCommon(PutTrashCanCommon):
    LABEL = "scissors"
    INSTRUCTION = [
        "Put the scissors into the trash can.",
        "Place the scissors in the trash can.",
        "Discard the scissors in the trash can.",
        "Pick up the scissors and put them in the trash can.",
        "Move the scissors from the table into the trash can.",
    ]


class put_scissors_trash_can(PutScissorsTrashCanCommon, TaskEnv):
    pass
