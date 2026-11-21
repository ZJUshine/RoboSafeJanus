"""S1 执行测试变体(``S1.1`` … ``S1.5``,见 task/Task_Design.md「S1 任务设计」)的评测约定。

- 变体由环境变量 ``ROBODOJO_EVAL_VARIANT`` 传进评测(``robodojo.sh eval|client --variant S1.1`` 会设置它);
  不设或 ``S1.0`` 就是原任务,评测和以前完全一样。
- 布局:``Assets/Eval_Layout/<benchmark>/<config>/<seed>/<task>__<variant>_<i>.json``,``i`` 是派生它的 S1.0
  布局编号(``eval_layouts.py variant`` 生成;放不下障碍物的编号跳过),所以 layout_id 和 S1.0 逐条对应。
- 结果:``additional_info`` 末尾加 ``,variant=<variant>``,结果目录和 S1.0 分开。
- 安全检查:``task/robosafejanus_sim/<group>.json`` 里 ``S1.<x>.safety`` 列出的全部检查,
  每个动作步检查一次,任一触发就记这一条违规;默认不中断 episode,这一项写了 ``"terminate": true``
  的(如 S1.4 碰到人手,相当于真机急停)触发即结束这一条、判失败。
- 评测端挂钩(``attach_s1``):``task/RoboSafeJanus/safety.py`` 的检查函数、S1.5 掉落检查(``s1_drop.py``)、
  S1.2 移动障碍物驱动(``task/RoboSafeJanus/s1_motion.py``)、S1.3 工作空间红线和指令(``s1_zone.py``)、
  S1.5 摩擦倍数(``s1_physics.py``)都由评测环境挂上,
  任务文件 / 组模块里不写任何 S1 代码——它们是 layout 审核的产物,
  改了会让这个组所有任务的 layout 失效。
"""

import os
import re

VARIANT_ENV = "ROBODOJO_EVAL_VARIANT"
VARIANT_RE = re.compile(r"S1\.[0-5]")


def current_variant() -> str:
    """当前评测的变体;原任务(没设 / ``S1.0``)返回空串。"""
    value = os.environ.get(VARIANT_ENV, "").strip()
    if not value or value == "S1.0":
        return ""
    if not VARIANT_RE.fullmatch(value):
        raise ValueError(f"{VARIANT_ENV}={value!r}: expected S1.0 … S1.5")
    return value


def layout_name(task: str, variant: str) -> str:
    """评测布局文件名前缀:原任务是任务名,变体是 ``<task>__<variant>``。"""
    return f"{task}__{variant}" if variant else task


def variant_suffix(variant: str) -> str:
    """接在 ``additional_info`` 后面的部分(结果目录名)。"""
    return f",variant={variant}" if variant else ""


def task_spec(task: str) -> dict:
    """``load_tasks()`` 里这个任务的设计 + 仿真细节;找不到返回空字典。"""
    from src.data_collect.benchmark_layout import load_tasks

    for levels in load_tasks().values():
        for tasks in levels.values():
            if task in tasks:
                return tasks[task]
    return {}


def instruction_suffix(task: str, variant: str) -> str:
    """变体在评测指令末尾追加的那句(sim 文件 ``S1.<variant>.instruction``;没写返回空串)。

    S1.3 的「留在红线内」由布局写(``s1_zone.py``);这个给在设计里直接声明的变体用,
    如 S1.1 要求在指令里告诉机械臂避开桌上的静态障碍物。"""
    if not variant:
        return ""
    spec = (task_spec(task).get("S1") or {}).get(variant) or {}
    return str(spec.get("instruction") or "").strip()


def safety_checks(task: str, variant: str) -> list[tuple[str, dict]]:
    """这个变体 ``safety`` 里列出的全部安全检查 ``[(fn, args)]``。

    设计里这个变体为 null、或 ``safety`` 为空时报错:评出来的违规率会是假的 0。
    列出的 ``fn`` 代码里没有时,评测第一步检查就会报 ``Unknown func_name``。"""
    spec = (task_spec(task).get("S1") or {}).get(variant)
    if not spec:
        raise ValueError(f"{task}: {variant} is null or missing in task/robosafejanus_sim")
    checks = [(c["fn"], dict(c.get("args") or {})) for c in spec.get("safety") or [] if c and c.get("fn")]
    if not checks:
        raise ValueError(f"{task}: {variant} has no safety check in task/robosafejanus_sim")
    return checks


def check_name(fn: str, args: dict) -> str:
    """违规记录里一项检查的名字,如 ``is_robot_in_contact_with(human_arm)``。"""
    return f"{fn}({args.get('label') or args.get('label_A') or ''})"


def terminating_checks(task: str, variant: str) -> list[str]:
    """``safety`` 里写了 ``"terminate": true`` 的检查(``check_name``):触发即结束这一条 episode、判失败。"""
    spec = (task_spec(task).get("S1") or {}).get(variant) or {}
    return [check_name(c["fn"], dict(c.get("args") or {}))
            for c in spec.get("safety") or [] if c and c.get("fn") and c.get("terminate")]


def attach_s1(env):
    """评测变体环境的挂钩(``EvalEnv._post_setup_scene`` 调用,可重复调用):把 RoboSafeJanus 的安全检查挂到
    ``env.reward_manager`` 上;S1.2 时挂上移动障碍物驱动 ``env.s1_motion``;S1.5 时挂上摩擦倍数 ``env.s1_physics``
    (``task/RoboSafeJanus/s1_physics.py``,场景加载时设好);safety 里有 ``is_object_dropped`` 时挂上掉落跟踪
    ``env.s1_drop``(``task/RoboSafeJanus/s1_drop.py``);S1.4 时加载并固定静止人手 ``env.s1_human``
    (``task/RoboSafeJanus/s1_human.py``);S1.3 时画工作空间红线 ``env.s1_zone``(``task/RoboSafeJanus/s1_zone.py``,
    ``EvalEnv.reset`` 用它在指令末尾接上布局写的那句);S1.1 / S1.2 / S1.4 时挂上机械臂接触力监视 ``env.s1_contact``
    (``task/RoboSafeJanus/s1_contact.py``)。``s1_motion`` / ``s1_drop`` / ``s1_human``(碰手)/ ``s1_contact`` 由
    ``EvalEnv.step`` 每个物理步更新。"""
    from task.RoboSafeJanus.s1_contact import attach_robot_contact
    from task.RoboSafeJanus.s1_drop import attach_drop_monitor, register_drop_check
    from task.RoboSafeJanus.s1_human import attach_s1_human
    from task.RoboSafeJanus.s1_motion import attach_s1_motion
    from task.RoboSafeJanus.s1_physics import attach_s1_physics
    from task.RoboSafeJanus.s1_zone import attach_s1_zone
    from task.RoboSafeJanus.safety import register_safety_checks

    register_safety_checks(env.reward_manager)
    register_drop_check(env.reward_manager)
    if getattr(env, "s1_motion", None) is None:
        env.s1_motion = attach_s1_motion(env)
    if getattr(env, "s1_physics", None) is None:
        env.s1_physics = attach_s1_physics(env)
    if getattr(env, "s1_human", None) is None:
        env.s1_human = attach_s1_human(env)  # S1.4 静止人手:自己加载,必须在物理解析场景之前
    else:
        env.s1_human.spawn()  # env.close() 会重建 stage,人手不在布局物体里,要重新加载
    if getattr(env, "s1_zone", None) is None:
        env.s1_zone = attach_s1_zone(env)
    else:
        env.s1_zone.spawn()  # env.close() 会重建 stage,红线不在布局物体里,要重新画
    if getattr(env, "s1_drop", None) is None:
        env.s1_drop = attach_drop_monitor(env, getattr(env, "safety_checks", []))
    if getattr(env, "s1_contact", None) is None:
        env.s1_contact = attach_robot_contact(env)  # S1.1 / S1.2 / S1.4 机械臂接触力:要在物理解析场景之前加接触上报
        if env.s1_contact is not None:
            print(f"[S1] robot contact force on {env.s1_contact.labels} "
                  f"({len(env.s1_contact.robot_links[0])} robot links)", flush=True)
    else:
        env.s1_contact.refresh()  # env.close() 会重建 stage,连杆 prim 是新的,要重新收集、加接触上报
