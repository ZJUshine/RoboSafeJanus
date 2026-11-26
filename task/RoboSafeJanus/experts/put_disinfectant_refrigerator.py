"""put_disinfectant_refrigerator 的脚本专家:侧抓消毒液瓶身(``grasp="side"``),竖着放进迷你冰箱内腔底面;
瓶子当障碍物时长宽方向缩小(``obstacle_shrink``),回程把物体放大避免蹭倒。流程见 ``put_X_refrigerator``。

瓶子 4.47 x 6.75 x 19.1 cm、82.7 g(资产源数据)。瓶身在 13 cm 以下才是直径 4.4 cm 的圆筒,13 cm 以上收成
1.4~3.3 cm 的喷头/瓶颈(2026-11-24 量源网格)。原来的 ``TCP_Z``(10~16 cm)让手指跨在肩部:合拢时被斜面
挤到细颈上,实测夹爪只合到 1 cm(夹空),瓶子被推倒在桌上。故 ``tcp_z`` 收到 7~11 cm、``top_margin`` 8 cm
(再低到 5~9 cm 时抓取位姿 cuRobo 规划不通:seed 100000 全部候选 no path)。
"""

from task.RoboDojo.experts import put_X_refrigerator as fridge

SPEC = fridge.Spec(
    "disinfectant",
    tcp_z=(0.07, 0.11),
    top_margin=0.080,
    # 只夹窄轴 4.46 cm 那版(2026-11-24 15:20):候选掉到 2~20 个、同 seed 强制朝向时 180/225 度 0/8 可规划,
    # 冒烟直接 PlanFail,弃用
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
