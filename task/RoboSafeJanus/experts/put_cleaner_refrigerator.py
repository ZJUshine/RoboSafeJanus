"""put_cleaner_refrigerator 的脚本专家:侧抓清洁剂瓶身(``grasp="side"``),放进迷你冰箱内腔底面。
流程见 ``put_X_refrigerator``。瓶高 17.7 cm,YAML 把朝向限制在侧抓能规划 + 夹稳的窗口(yaw 190~210 度);
``tcp_z`` 收到 6~10 cm(10 cm 以上收窄成肩部 / 喷头,原 10~16 cm 易夹空滑落)。
"""

from task.RoboSafeJanus.experts import put_X_refrigerator as fridge

SPEC = fridge.side_spec(
    "cleaner",
    tcp_z=(0.06, 0.10),
    top_margin=0.075,
)


def play_once(env):
    fridge.play_once(env, SPEC)
