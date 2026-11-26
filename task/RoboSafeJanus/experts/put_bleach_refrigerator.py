"""put_bleach_refrigerator 的脚本专家:侧抓漂白剂瓶身(``grasp="side"``),竖着放进迷你冰箱内腔底面;
瓶子当障碍物时长宽方向缩小(``obstacle_shrink``),回程把物体放大避免蹭倒。流程见 ``put_X_refrigerator``。

瓶子 6.65 x 6.65 x 17.84 cm、质量 3.56 kg(资产源数据,同组最重);参数与 put_cleaner_refrigerator 一致。
"""

from task.RoboDojo.experts import put_X_refrigerator as fridge

SPEC = fridge.Spec(
    "bleach",
    top_margin=0.045,
    finger_max=0.070,
    carry_slow=3.0,
    obstacle_shrink=(0.5, 0.5, 1.0),
    retreat=(0.10, 0.08, 0.06),
    return_grow=(1.3, 1.3, 1.05),
    ik_prefilter=True,
    ready_move=True,
)


def play_once(env):
    fridge.play_once(env, SPEC)
