"""start_microwave 的脚本专家:门关着,右臂伸到控制面板把 START 按下去。流程见 ``start_X_microwave``(``Spec.push``)。"""

from task.RoboSafeJanus.experts import start_X_microwave as start

SPEC = start.Spec("microwave", push=True)


def play_once(env):
    start.play_once(env, SPEC)
