"""put_mango_refrigerator 的脚本专家:流程见 ``put_X_refrigerator``,芒果矮(6.6 x 9.8 x 5.1 cm),自上而下沿短边抓
(``grasp="top"``)。迷你冰箱内腔有 40 cm 高,松手时竖着放(``INSERT_PITCHES`` 先试 0 度)。
"""

from task.RoboSafeJanus.experts import put_X_refrigerator as fridge

SPEC = fridge.top_spec("mango")


def play_once(env):
    fridge.play_once(env, SPEC)
