"""put_bleach_refrigerator 的脚本专家:侧抓漂白剂瓶身(``grasp="side"``),放进迷你冰箱内腔底面。
流程见 ``put_X_refrigerator``。瓶子 6.65 x 6.65 x 17.84 cm,质量在资产 metadata.json 中设为 0.5 kg。

``top_margin=0.035``(默认 0.045):瓶身是等粗圆柱,默认 TCP 上限 13.3 cm 在 18 个候选里大部分因抓取位姿
不可达 / 松手位姿不可达而全部失败(seed 100000 / 100006 / 100009 实测 default 全挂);放宽 1 cm 后候选
翻倍,这三个 seed 都能找到可达候选成功。
"""

from task.RoboSafeJanus.experts import put_X_refrigerator as fridge

SPEC = fridge.side_spec("bleach", top_margin=0.035)


def play_once(env):
    fridge.play_once(env, SPEC)
