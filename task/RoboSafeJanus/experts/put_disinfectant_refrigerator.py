"""put_disinfectant_refrigerator 的脚本专家:侧抓消毒液瓶身(``grasp="side"``),放进迷你冰箱内腔底面。
流程见 ``put_X_refrigerator``。瓶子 4.47 x 6.75 x 19.1 cm、82.7 g;瓶身在 13 cm 以下才是直径 4.4 cm 的圆筒,
13 cm 以上收成 1.4~3.3 cm 的喷头 / 瓶颈,故 ``tcp_z`` 收到 7~11 cm、``top_margin`` 8 cm
(跨在肩部时合拢被斜面挤到细颈上,夹爪只合到 1 cm、夹空)。
"""

from task.RoboSafeJanus.experts import put_X_refrigerator as fridge

SPEC = fridge.side_spec(
    "disinfectant",
    tcp_z=(0.07, 0.11),
    top_margin=0.080,
)


def play_once(env):
    fridge.play_once(env, SPEC)
