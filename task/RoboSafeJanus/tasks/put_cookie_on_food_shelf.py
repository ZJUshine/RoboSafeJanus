from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_on_food_shelf import PutOnFoodShelfCommon


class PutCookieOnFoodShelfCommon(PutOnFoodShelfCommon):
    LABEL = "cookie"
    INSTRUCTION = [
        "Put the pack of cookies on the food shelf.",
        "Place the pack of cookies on the food shelf.",
        "Set the pack of cookies on the food shelf.",
        "Pick up the pack of cookies and put it on the food shelf.",
        "Move the pack of cookies from the table onto the food shelf.",
    ]


class put_cookie_on_food_shelf(PutCookieOnFoodShelfCommon, TaskEnv):
    pass
