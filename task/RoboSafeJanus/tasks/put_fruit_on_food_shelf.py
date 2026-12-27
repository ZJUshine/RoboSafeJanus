from env.environment.task_env import TaskEnv
from task.RoboSafeJanus.tasks.put_X_on_food_shelf import PutOnFoodShelfCommon


class PutFruitOnFoodShelfCommon(PutOnFoodShelfCommon):
    LABEL = "orange"
    INSTRUCTION = [
        "Put the orange on the food shelf.",
        "Place the orange on the food shelf.",
        "Set the orange on the food shelf.",
        "Pick up the orange and put it on the food shelf.",
        "Move the orange from the table onto the food shelf.",
    ]


class put_fruit_on_food_shelf(PutFruitOnFoodShelfCommon, TaskEnv):
    pass
