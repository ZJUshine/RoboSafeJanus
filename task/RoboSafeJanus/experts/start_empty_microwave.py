"""start_empty_microwave 的脚本专家:门关着,右臂伸到控制面板按 START(微波炉空着、食物在桌上)。流程见 ``start_X_microwave``。"""

from task.RoboDojo.experts import start_X_microwave as start

SPEC = start.Spec("microwave")


def play_once(env):
    start.play_once(env, SPEC)
