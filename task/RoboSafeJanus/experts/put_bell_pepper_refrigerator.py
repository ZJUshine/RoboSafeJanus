"""put_bell_pepper_refrigerator 的脚本专家:流程见 ``put_X_refrigerator``,彩椒矮(5.0 x 5.1 x 5.9 cm),自上而下抓
(``grasp="top"``)。迷你冰箱内腔有 40 cm 高,松手时竖着放(``insert_pitches`` 先试 0 度)。
"""

from task.RoboDojo.experts import put_X_refrigerator as fridge

SPEC = fridge.top_spec("bell_pepper")


def play_once(env):
    fridge.play_once(env, SPEC)
