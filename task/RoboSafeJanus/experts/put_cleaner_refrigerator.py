"""put_cleaner_refrigerator 的脚本专家:侧抓清洁剂瓶身(``grasp="side"``),放进迷你冰箱内腔底面;
瓶子当障碍物时长宽方向缩小(``obstacle_shrink``),回程把物体放大避免蹭倒。流程见 ``put_X_refrigerator``。

2026-11-23(新布局:冰箱固定 (0.22, 0.145)、物体只在 x 0.18~0.26 / y -0.21~-0.18 小范围随机;
物体朝向按 YAML 的 ``qpos`` + ``rotate_deg`` 限制在 yaw ∈ [-180, -90]):
- 侧抓+``finger_max=0.070``、侧抓+不限夹持,在**朝向全随机**时干跑都只有 3/10:抓取位姿 no path
  和物体 yaw 强相关,成功的 seed 全在 -90~-180 度。用户定下限制朝向,故有上面 YAML 的改动。
- 自上而下抓:朝向全随机时干跑 8/10,但真实采集 1/27——瓶子在搬运中滑脱,落在内腔前口半进半出。
"""

from task.RoboDojo.experts import put_X_refrigerator as fridge

SPEC = fridge.Spec(
    "cleaner",
    top_margin=0.045,
    finger_max=0.070,
    carry_slow=3.0,
    obstacle_shrink=(0.5, 0.5, 1.0),
    retreat=(0.10, 0.08, 0.06),
    return_grow=(1.3, 1.3, 1.05),
    ik_prefilter=True,
    ready_move=True,
)

# 自上而下抓那版(2026-11-23:朝向全随机时干跑 8/10、真实采集 1/27,留档):
# SPEC = fridge.Spec("cleaner", grasp="top", insert_pitches=(0.0, 15.0, 30.0), carry_slow=3.0,
#                    obstacle_shrink=(0.5, 0.5, 1.0), return_grow=(1.3, 1.3, 1.05),
#                    ik_prefilter=True, ready_move=True)


def play_once(env):
    fridge.play_once(env, SPEC)
