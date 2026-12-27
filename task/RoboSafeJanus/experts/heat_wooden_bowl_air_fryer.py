from task.RoboSafeJanus.experts import heat_X_air_fryer as af

# 2026-12-11:试过 place_x=0.0(篮中心,空气炸锅左移 6 cm 时)= 4/25,规划失败 12 次(右臂够不到),
# 已回退到默认 PLACE_X=-0.04;Spec 里的 place_x / place_y / release_gaps 机制保留,以后按任务覆盖。
SPEC = af.Spec(label="wooden_bowl")


def play_once(env):
    af.play_once(env, SPEC)
