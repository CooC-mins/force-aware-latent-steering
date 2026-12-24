"""snapshot_bank —— MuJoCo 卡阻快照题库（v2，2026-12-16）。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §4.3 实现。逐位等价机制
（2026-12-16 debug_snapshot_diff 逐层实证，详见 step2_snapshot/STEP2 报告）：

robosuite 的 env.step 最后一个 mj_step 之后不再 forward，因此 episode 中段的
「派生量」（site_xpos、接触力 qfrc/efc、observables、甚至 obs）全部比 qpos 滞后一个
子步（stale frame）。直接存 qpos 恢复后重 forward 会算出「更正」的值，与原始轨迹
所见的 stale 值相差一个子步运动量（~1e-4），导纳层/策略据此立即分叉。

【对称协议】capture 与 restore 使用完全相同的操作序列：
  1. mj_forward（把全部派生量推进到与当前 qpos 一致；同时把 qacc_warmstart 推进为
     qacc(Q,V,ctrl)，使后续求解器初值确定化）
  2. 读写全部状态字段：
     - MuJoCo 层：time / qpos / qvel / ctrl / qacc_warmstart
     - 控制器层（OSC_POSE）：goal_pos / goal_ori（interpolation=null 无插值记忆）
     - 夹爪层（PandaGripper）：current_action（滞后积分器）
     - 导纳层：NormalAdmittance.y_state
  3. obs 经 obs_fn 在 forward 之后重读（robomimic get_observation 不触发 forward），
     快照原样存取——保证恢复后策略输入逐位一致。

  【fix ④，2026-12-18】restore 禁止调用 ctrl.update(force=True)：
  robosuite base_controller.update() 内部必做 sim.forward()，且 new_update 一旦置位
  不复位——每个 env.step 实际经 set_goal→update / run_controller→update 各 forward
  一次。restore 若额外 update(force=True)，RST 链会比 REF 链恰好多一轮求解器精炼
  （qacc_warmstart 差 ~1e-12），接触分岔处被混沌放大（实证：760009 err_f=9.3e-4、
  760002 err_f=1.26；删除后重放首步的 set_goal→update() 会以相同初值自动补做那次
  forward 并刷新 Jacobian/mass_matrix 缓存，两侧逐位一致）。
  【fix ⑤，2026-12-18】qpos 必须存 forward 之前的值：mj_forward 会就地归一化
  自由关节四元数，而对已归一化四元数再归一化在位级别非幂等（差 1 ulp）。
  若存 forward 后的 qpos，restore 的 forward 会二次归一化（实证：760002
  qpos 差 2.2e-16 → 接触力 ~1e-15 → 混沌放大到 err_f=1.26）。存 forward 前的
  qpos 后，restore 的 forward 从完全相同输入重放同一次归一化，逐位对称。
  【fix ⑥，2026-12-18】restore 必须置 ctrl.new_update=True（但不得调 update()）：
  base_controller.update() 运行后自清 new_update=False，run_controller 末尾置回 True。
  热进程锁存点该标志恒为 True；冷进程（新构造 controller）__init__ 的 update 已将其
  消费为 False。若不置位，重放首步 set_goal→update() 被跳过，目标由初始零位姿势的
  陈旧缓存计算（实证：跨进程单测 760002 首步 goal_pos 偏 0.20m、torque 差 80+，
  同进程单测因热进程标志天然为 True 而掩盖）。置位后首步 set_goal→update() 恰好
  执行那一次对称 forward（不额外多跑），冷热进程逐位一致。
  【fix ⑦，2026-12-18】ctrl.initial_joint（OSC 零空间姿态目标）必须入快照：
  robosuite 每次 env.reset 重建 controller 并以当时关节角为 initial_joint（含 reset
  噪声）；冷进程 restore 时它是构造 reset 的值，与采集 episode 相差一个噪声样本
  （实证 d=5.7e-2 → 恒定零空间力矩差 ~0.13 N·m）。
  【fix ⑧，2026-12-18】robosuite Observable 采样相位状态必须入快照：
  Observable.update() 内部维护 (_time_since_last_sample, _sampled,
  _current_observed_value)，按 control_freq 节流采样——返回的 obs 可滞后一个控制
  周期，相位由历史决定。冷进程该状态为初值（相位不同），物理逐位一致但 obs 差
  ~8e-3（快变的 gripper_qpos 通道最显著），经 DP 输入放大为动作分叉。快照存取
  每个 observable 的三元组后，冷热进程 obs 逐位一致。

【Step 2 门槛】等价单测：恢复快照后输入相同 5 个固定噪声 chunk，
(eef_pos, f_ctl_norm) 序列最大绝对误差 < 1e-6（实际达 0.0）。
"""
import copy

import mujoco
import numpy as np


def capture_stuck_snapshot(env, sim, rob, admittance, meta: dict, obs_fn=None) -> dict:
    """在 chunk 边界抓取完整状态（先 forward 推进派生量，再捕获）。meta 存 provenance。

    obs_fn：无参可调用，返回当前包装后策略观测（23D）；在 mj_forward 之后调用，
    保证 obs 与 qpos 一致且与恢复后返回的 obs 逐位相同。
    """
    data = sim.data._data
    model = sim.model._model
    assert model.na == 0, f"model.na={model.na} != 0：存在执行器状态，需扩展快照字段"
    # 关键：保存 forward 之前的 warmstart（=上一个 mj_step 的 qacc）。
    # restore 必须在相同 warmstart 初值下重放 forward，约束求解路径才逐位一致；
    # 若存 forward 后的值，双方求解器初值相差一步，接触力差 ~1e-13 并被混沌放大。
    # 同理必须保存 forward 之前的 qpos（fix ⑤）：forward 就地归一化自由关节
    # 四元数且非位级幂等，存后的值会被 restore 的 forward 二次归一化（1 ulp）。
    warmstart_pre = np.array(data.qacc_warmstart, dtype=np.float64, copy=True)
    qpos_pre = np.array(data.qpos, dtype=np.float64, copy=True)
    mujoco.mj_forward(model, data)          # 对称协议第 1 步（见模块 docstring）
    ctrl = rob.controller
    snap = {
        "time": float(data.time),
        "qpos": qpos_pre,
        "qvel": np.array(data.qvel, dtype=np.float64, copy=True),
        "ctrl": np.array(data.ctrl, dtype=np.float64, copy=True),
        "qacc_warmstart": warmstart_pre,
        "ctrl_goal_pos": np.array(ctrl.goal_pos, dtype=np.float64, copy=True),
        "ctrl_goal_ori": np.array(ctrl.goal_ori, dtype=np.float64, copy=True),
        # fix⑦（2026-12-18）：OSC 零空间姿态目标。robosuite 每次 env.reset 重建 controller
        # 并把当时关节角记入 initial_joint（含 reset 噪声）；冷进程里它是构造 reset 的值，
        # 与采集 episode 的值差一个噪声样本（实证 d_init_joint=5.7e-2 → 恒定零空间力矩差
        # ~0.13 N·m）。必须随快照存取。
        "ctrl_initial_joint": np.array(ctrl.initial_joint, dtype=np.float64, copy=True)
            if hasattr(ctrl, "initial_joint") else None,
        "gripper_current_action": np.array(rob.gripper.current_action, dtype=np.float64, copy=True),
        "adm_y_state": np.array(admittance.y_state, dtype=np.float64, copy=True) if admittance is not None else None,
        "obs": np.array(obs_fn(), dtype=np.float64, copy=True) if obs_fn is not None else None,
        # fix⑧：Observable 节流采样状态（相位 + 缓存值），见模块 docstring。
        # 注意必须在 obs_fn() 之后抓取：obs_fn 的 get_observation(force_update=True)
        # 会强制刷新所有 observable（改变其内部状态）。
        "observable_states": {
            name: (float(o._time_since_last_sample), bool(o._sampled),
                   np.array(o._current_observed_value, dtype=np.float64, copy=True))
            for name, o in env._observables.items()
        },
        "meta": copy.deepcopy(meta),
    }
    return snap


def restore_stuck_snapshot(env, sim, rob, admittance, snap: dict):
    """恢复卡阻瞬间完整状态（与 capture 对称）。返回快照中的 obs（未存则为 None）。"""
    data = sim.data._data
    model = sim.model._model
    data.time = float(snap["time"])
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    data.ctrl[:] = snap["ctrl"]
    data.qacc_warmstart[:] = snap["qacc_warmstart"]
    mujoco.mj_forward(model, data)          # 对称协议：与 capture 相同的 forward

    ctrl = rob.controller
    ctrl.goal_pos = np.array(snap["ctrl_goal_pos"], dtype=np.float64, copy=True)
    ctrl.goal_ori = np.array(snap["ctrl_goal_ori"], dtype=np.float64, copy=True)
    # fix ④：不得在此 ctrl.update(force=True)——那会多做一次 forward，破坏与 capture
    # 的对称。fix ⑥：但必须置 new_update=True（热进程锁存点该标志恒为 True，冷进程
    # 构造后为 False）——重放首步 set_goal/run_controller 内部的 update() 借此恰好
    # 执行那一次对称 forward 并刷新控制器缓存，冷热进程逐位一致。
    if hasattr(ctrl, "new_update"):
        ctrl.new_update = True
    if snap.get("ctrl_initial_joint") is not None and hasattr(ctrl, "initial_joint"):
        ctrl.initial_joint = np.array(snap["ctrl_initial_joint"], dtype=np.float64, copy=True)

    rob.gripper.current_action = np.array(snap["gripper_current_action"], dtype=np.float64, copy=True)
    if admittance is not None and snap.get("adm_y_state") is not None:
        admittance.y_state[:] = snap["adm_y_state"]
    # fix⑧：恢复 Observable 节流采样状态
    obs_states = snap.get("observable_states")
    if obs_states:
        for name, (tls, sampled, val) in obs_states.items():
            o = env._observables[name]
            o._time_since_last_sample = float(tls)
            o._sampled = bool(sampled)
            o._current_observed_value = np.array(val, dtype=np.float64, copy=True)

    return snap.get("obs")


def snapshot_sha256(snap: dict) -> str:
    """物理状态字段的指纹（meta 除外），用于题库完整性核验。"""
    import hashlib
    h = hashlib.sha256()
    for k in ("time",):
        h.update(repr(snap[k]).encode())
    for k in ("qpos", "qvel", "qacc_warmstart", "ctrl", "ctrl_goal_pos", "ctrl_goal_ori",
              "ctrl_initial_joint", "gripper_current_action", "adm_y_state", "obs"):
        v = snap.get(k)
        if v is not None:
            h.update(np.ascontiguousarray(np.asarray(v, dtype=np.float64)).tobytes())
    return h.hexdigest()
