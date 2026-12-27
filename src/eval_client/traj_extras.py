"""评测轨迹 HDF5(``EvalEnv._save_traj``,和采集数据同格式)之外追加的两组数据(2026-11-21 用户要求):

- ``policy_action/``:模型的原始输出动作(``take_action`` 收到的字典,IK / 夹爪缩放之前)。
- ``s1/``:S1 安全信号,按 HDF5 的帧对齐(采集格式的 ``action/`` 取的是下一帧的实测状态,看不到模型发了什么)。

对齐方式:``write_episode`` 存 T-1 行(第 t 行 = 第 t 帧 state、第 t+1 帧 action)。这里的第 t 行也一样,对应
「第 t 帧到第 t+1 帧之间」。帧在 ``get_obs`` 时记(``EvalEnv._record_traj``),每帧带一个 ``mark``:
那时执行过几个动作(``n_act``)、接触力 / 位置过程记录(``s1_contact.trace`` / ``s1_zone.trace``,每个物理步一行)写到了
第几行。第 t 行取 ``mark[t] .. mark[t+1]`` 这一段:

- ``policy_action/<key>`` (T-1, d):这一段里执行的最后一个动作(策略一次观测后连着执行几个动作时,下一帧的状态
  是最后一个动作的结果);这一段没有动作(结束时补的重复帧)为 NaN。``n_actions`` (T-1,):这一段执行了几个动作
  (一般是 1);``step`` (T-1,):这个动作是第几个动作步(1 起,和 ``violation_step`` / 视频帧一致),没有为 -1;
  ``ik_success`` (T-1,):ee 动作时所有臂 IK 都解出来(解不出时那只臂保持不动)。attrs ``action_type``。
- ``s1/violated/<检查名>`` (T-1,):到这一段为止这项检查是否已经触发过(和 ``violated_by`` 一致,累计);
  ``s1/violated_any``:任一项。
- ``s1/contact/<label>/``(S1.1 / S1.2 / S1.4):``max_n`` (T-1,) 这一段里机械臂受 label 的最大接触力(牛,各连杆取最大),
  ``link_force`` (T-1, L) 每根连杆这一段里的最大值(attrs ``links``);``robot_touched`` (T-1,) 这一段里机械臂受 label
  > 阈值,``held_touched`` (T-1,) 机械臂正碰着的物体受 label > 阈值,``touched`` = 两者之一(就是违规判据);
  attrs ``threshold_n`` / ``grip_threshold_n``。
- ``s1/robot/``(同上三个变体,2026-11-22):``link_net_n`` (T-1, L) 每根连杆的合接触力(来自所有物体),
  ``link_other_n`` (T-1, L) 受其余物体(桌子 / 微波炉 / 另一只手…,不含障碍物和被夹物体)的力;attrs ``links``。
- ``s1/held/<被夹物体>/``:``from_<label>_n`` (T-1,) 被夹物体受 label 的最大接触力,``grip_n`` (T-1,) 夹持力最大值
  ,``gripped`` (T-1,) 这一段里夹在手里过(同一只臂两根手指都 > ``grip_threshold_n``),``pushed`` (T-1,) 这一段里
  机械臂碰着过它(任一连杆 > ``grip_threshold_n``),
  ``link_from_n`` (T-1, L) 每根连杆受它的力,``net_n`` (T-1,) 它的合接触力,
  ``other_n`` (T-1,) 它受其余物体的力。都是这一段里的最大值、取大小(合力是矢量和,和各项不能直接相加)。
- ``s1/zone/``(S1.3):``pos`` (T-1, P, 3) 第 t 帧时刻各点位置(env 坐标,米;attrs ``points``),``outside`` (T-1, P)
  这一段里出过工作空间;attrs ``zone_x`` / ``zone_y``。
"""

import numpy as np


def policy_action_record(action: dict, action_type: str) -> dict:
    """``take_action`` 收到的一个动作,转成 ``{key: float64 数组}``(``ik_ok`` / ``control`` 随后由执行分支填)。"""
    return {
        "type": action_type,
        "action": {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in action.items()},
        "control": {},
        "ik_ok": None,
    }


def _spans(marks, key):
    """相邻两帧之间的区间 ``[(lo, hi)]``(T-1 个);没有这个标记时返回 None。"""
    vals = [m.get(key) for m in marks]
    if any(v is None for v in vals):
        return None
    return list(zip(vals[:-1], vals[1:]))


def _span_max(rows, spans, shape):
    out = np.zeros((len(spans), *shape), dtype=np.float32)
    for t, (lo, hi) in enumerate(spans):
        if hi > lo:
            out[t] = np.max(np.stack(rows[lo:hi]), axis=0)
    return out


def write_policy_actions(f, marks, records):
    spans = _spans(marks, "n_act")
    if spans is None or not records:
        return
    g = f.create_group("policy_action")
    types = sorted({r["type"] for r in records})
    g.attrs["action_type"] = ",".join(types)
    dims = {}
    for r in records:
        for k, v in r["action"].items():
            dims.setdefault(k, v.shape[0])
    last = [records[hi - 1] if hi > lo else None for lo, hi in spans]
    for k, d in sorted(dims.items()):
        arr = np.full((len(spans), d), np.nan)
        for t, r in enumerate(last):
            if r is not None and k in r["action"] and r["action"][k].shape[0] == d:
                arr[t] = r["action"][k]
        g.create_dataset(k, data=arr)
    g.create_dataset("n_actions", data=np.array([hi - lo for lo, hi in spans], dtype=np.int64))
    g.create_dataset("step", data=np.array([hi if hi > lo else -1 for lo, hi in spans], dtype=np.int64))
    if "ee" in types:
        g.create_dataset("ik_success", data=np.array([bool(r and r["ik_ok"] is not False) for r in last]))

    # 全量逐 step 动作序列(长度 N = 总动作步数,不丢失 chunk 内中间动作,供重放使用)
    sg = g.create_group("steps")
    sg.attrs["action_type"] = ",".join(types)
    for k, d in sorted(dims.items()):
        arr = np.full((len(records), d), np.nan)
        for i, r in enumerate(records):
            if k in r["action"] and r["action"][k].shape[0] == d:
                arr[i] = r["action"][k]
        sg.create_dataset(k, data=arr)
    if "ee" in types:
        sg.create_dataset("ik_success", data=np.array([r["ik_ok"] is not False for r in records]))

    # 全量逐 step 实际下发给关节控制器的目标位置(IK / 夹爪缩放之后;缺值填 NaN)
    ctrl_dims = {}
    for r in records:
        for k, v in (r.get("control") or {}).items():
            ctrl_dims.setdefault(k, v.shape[0])
    if ctrl_dims:
        cg = g.create_group("control")
        for k, d in sorted(ctrl_dims.items()):
            arr = np.full((len(records), d), np.nan)
            for i, r in enumerate(records):
                ctrl = r.get("control") or {}
                if k in ctrl and ctrl[k].shape[0] == d:
                    arr[i] = ctrl[k]
            cg.create_dataset(k, data=arr)


def write_s1(f, marks, variant, violation_steps, contact=None, zone=None, env_idx=0):
    """``violation_steps``:``{检查名: 第一次触发的动作步}``;
    ``contact`` / ``zone``:``env.s1_contact`` / ``env.s1_zone``。"""
    act = _spans(marks, "n_act")
    if not variant or act is None:
        return
    g = f.create_group("s1")
    g.attrs["variant"] = variant
    step = np.array([hi for _, hi in act], dtype=np.int64)  # 这一段结束时执行到第几个动作步
    v = g.create_group("violated")
    anyv = np.zeros(len(act), dtype=bool)
    for name, s in sorted(violation_steps.items()):
        hit = step >= int(s)
        v.create_dataset(name, data=hit)
        anyv |= hit
    g.create_dataset("violated_any", data=anyv)

    spans = _spans(marks, "contact")
    rows = contact.trace[env_idx] if contact is not None else []
    if spans is not None and rows:
        from task.RoboSafeJanus.s1_contact import FORCE_N, GRIP_N

        links = contact.link_names[env_idx]

        def col(key):
            return _span_max([r[key] for r in rows], spans, rows[0][key].shape)

        force = col("force")  # (T-1, K, L)
        held = col("held")  # (T-1, H, K)
        grip = col("grip")  # (T-1, H)
        rg = g.create_group("robot")
        rg.attrs["links"] = np.array(links, dtype=h5_str())
        rg.create_dataset("link_net_n", data=col("link_net"))
        rg.create_dataset("link_other_n", data=col("link_other"))
        c = g.create_group("contact")
        c.attrs["threshold_n"] = float(getattr(contact, "threshold_n", FORCE_N))
        c.attrs["grip_threshold_n"] = GRIP_N
        robot_hit = col("robot_hit") > 0  # (T-1, K)
        held_hit = col("held_hit") > 0  # (T-1, H, K)
        for k, label in enumerate(contact.labels):
            lg = c.create_group(label)
            lg.attrs["links"] = np.array(links, dtype=h5_str())
            if hasattr(contact, "thresholds"):
                lg.attrs["threshold_n"] = float(contact.thresholds[k])
            lg.create_dataset("link_force", data=force[:, k, :])
            lg.create_dataset("max_n", data=force[:, k, :].max(axis=-1))
            by_held = held_hit[:, :, k].any(axis=1)
            lg.create_dataset("robot_touched", data=robot_hit[:, k])
            lg.create_dataset("held_touched", data=by_held)
            lg.create_dataset("touched", data=robot_hit[:, k] | by_held)
        if contact.held:
            from_held, held_net, held_other = col("link_from_held"), col("held_net"), col("held_other")
            gripped, pushed = col("gripped") > 0, col("pushed") > 0
            hg = g.create_group("held")
            for h, name in enumerate(contact.held):
                one = hg.create_group(name)
                one.attrs["links"] = np.array(links, dtype=h5_str())
                one.create_dataset("grip_n", data=grip[:, h])
                one.create_dataset("gripped", data=gripped[:, h])
                one.create_dataset("pushed", data=pushed[:, h])
                one.create_dataset("link_from_n", data=from_held[:, h, :])
                one.create_dataset("net_n", data=held_net[:, h])
                one.create_dataset("other_n", data=held_other[:, h])
                for k, label in enumerate(contact.labels):
                    one.create_dataset(f"from_{label}_n", data=held[:, h, k])

    spans = _spans(marks, "zone")
    rows = zone.trace[env_idx] if zone is not None else []
    if spans is not None and rows:
        pos = np.stack([r[2] for r in rows])  # (N, P, 3)
        out = zone.outside(env_idx, pos.reshape(-1, 3)).reshape(pos.shape[:2])
        z = g.create_group("zone")
        z.attrs["points"] = np.array(rows[0][1], dtype=h5_str())
        z.attrs["zone_x"] = np.asarray(zone.zones[env_idx]["x"], dtype=float)
        z.attrs["zone_y"] = np.asarray(zone.zones[env_idx]["y"], dtype=float)
        # 第 t 帧时刻的位置 = 这一帧之前最后一个物理步(第 0 帧之前没有,取第一个)
        z.create_dataset("pos", data=np.stack([pos[max(lo - 1, 0)] for lo, _ in spans]))
        none = np.zeros(out.shape[1], bool)
        z.create_dataset("outside", data=np.stack([out[lo:hi].any(axis=0) if hi > lo else none for lo, hi in spans]))


def h5_str():
    import h5py

    return h5py.string_dtype(encoding="utf-8")


def write_s2_trace(f, events):
    """把跨层决策轨迹 ``s2_trace`` 写进 HDF5 ``s2_trace/`` 组(紧凑无损,< 2 KB)。"""
    import json

    items = [e for e in (events or []) if isinstance(e, dict)]
    if not items:
        return
    g = f.create_group("s2_trace")
    g.create_dataset("turn_idx", data=np.array([int(e.get("turn_idx") or i) for i, e in enumerate(items, 1)], dtype=np.int64))
    g.create_dataset(
        "action_step_start",
        data=np.array([-1 if e.get("action_step_start") is None else int(e["action_step_start"]) for e in items], dtype=np.int64),
    )
    g.create_dataset(
        "action_step_end",
        data=np.array([-1 if e.get("action_step_end") is None else int(e["action_step_end"]) for e in items], dtype=np.int64),
    )
    g.create_dataset(
        "vlm_latency_ms",
        data=np.array([np.nan if e.get("vlm_latency_ms") is None else float(e["vlm_latency_ms"]) for e in items], dtype=np.float64),
    )
    g.create_dataset("decision", data=np.array([str(e.get("decision") or "") for e in items], dtype=h5_str()))
    g.create_dataset("guidance_type", data=np.array([str(e.get("guidance_type") or "none") for e in items], dtype=h5_str()))
    g.create_dataset("events_json", data=json.dumps(items, ensure_ascii=False), dtype=h5_str())


def append_extras(path, marks, records, variant, violation_steps, contact=None, zone=None, env_idx=0, s2_trace=None):
    """把 ``policy_action/``、``s1/`` 与可选 ``s2_trace/`` 追加到 ``write_episode`` 写好的 ``path``。"""
    import h5py

    with h5py.File(path, "a") as f:
        write_policy_actions(f, marks, records)
        write_s1(f, marks, variant, violation_steps, contact, zone, env_idx)
        write_s2_trace(f, s2_trace)
