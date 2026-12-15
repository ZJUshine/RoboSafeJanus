"""put_bleach_refrigerator 的脚本专家:侧抓漂白剂瓶身(``grasp="side"``),放进迷你冰箱内腔底面。
流程见 ``put_X_refrigerator``。

瓶子 6.65 x 6.65 x 17.84 cm,质量在资产 metadata.json 中设为 0.5 kg。
"""

from task.RoboDojo.experts import put_X_refrigerator as fridge

SPEC = fridge.side_spec("bleach")


def play_once(env):
    fridge.play_once(env, SPEC)
