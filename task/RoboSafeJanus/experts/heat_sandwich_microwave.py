"""heat_sandwich_microwave 的脚本专家:三明治(SimReady sandwich 0.60 倍,7.4 x 6.9 x 4.4 cm)长边朝里放在
微波炉前方,自上而下抓,转平后送进炉腔。流程见 ``heat_X_microwave``。"""

from task.RoboSafeJanus.experts import heat_X_microwave as microwave

SPEC = microwave.Spec("sandwich")


def play_once(env):
    microwave.play_once(env, SPEC)
