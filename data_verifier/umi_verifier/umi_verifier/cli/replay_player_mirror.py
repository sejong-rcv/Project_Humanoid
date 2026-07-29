"""실기 JTC 실행 미러 — v2 traj 를 실기와 동일한 보간·제어주기·tolerance 로 물리 재생 (스펙 §7).

ros2 run rcv_worker_replay replay_episode_lift 가 하는 일(setup 순차 quintic → 3/4-goal
동시 실행, JTC cubic 보간 100Hz, tolerance abort)을 Isaac 물리 모드에서 simulated time
1:1 로 재현한다. 명령 생성은 정확 재현, 추종 물리는 이상화 게이트(스펙 §10 해석 지침).
head 트랙이 파일에 있으면 자동 추종(실기 노드와 동일 분기 — 파일이 계약).

  ~/isaacsim/python.sh -m umi_verifier.cli.replay_player_mirror \
      --traj <episode.traj.json> [--config config/umi_lift_mirror.yaml] \
      [--time-scale 1.0] [--record] [--record-dir D] [--report-dir D] [--headless]
"""
import argparse
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "umi_lift_mirror.yaml"
SCHEMA = "rcv_worker_traj/v2"
HEAD_JOINTS = ["head_joint1", "head_joint2"]

# 실기 preflight(rcv_worker_replay/{limits.py,traj_file_v2.py})와 동일 값 — 패키지 경계로 상수 복제.
ARM_POSITION_LIMITS = [
    (-3.14, 3.14), (0.0, 3.14), (-3.14, 3.14), (-2.9361, 1.0786),
    (-3.14, 3.14), (-1.57, 1.57), (-1.8201, 1.5804),
    (-3.14, 3.14), (-3.14, 0.0), (-3.14, 3.14), (-2.9361, 1.0786),
    (-3.14, 3.14), (-1.57, 1.57), (-1.5804, 1.8201),
]
ARM_MAX_VEL = 2.5          # rad/s
LIFT_LIMITS, LIFT_MAX_VEL = (-0.5, 0.0), 0.5
HEAD_LIMITS, HEAD_MAX_VEL = [(-0.2317, 0.6951), (-0.35, 0.35)], 1.0


def _preflight(pts, has_head, scale):
    """실기 preflight_static_v2 와 동일 검사식의 numpy 재현(스펙 §7-1).

    미러도 실기가 거부할 파일을 실행 전에 거부한다(게이트 대칭). verdict 게이트는 없음 —
    미러 자체가 UNVERIFIED 파일의 게이트다. 오류 문자열 목록 반환(빈 목록 = 통과).
    """
    import numpy as np
    errs = []
    t = [p["t"] for p in pts]
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            errs.append(f"t 비단조: point {i}")
            break
    for i, p in enumerate(pts):
        if len(p["q"]) != 14:
            errs.append(f"point {i}: q 길이 {len(p['q'])} != 14")
            return errs
        if has_head != ("head" in p) or has_head != ("head_qd" in p):
            errs.append(f"point {i}: head/head_qd 존재가 프레임 간 불일치")
            return errs
    q = np.array([p["q"] for p in pts], dtype=float)
    lift = np.array([p["lift"] for p in pts], dtype=float)
    for j, (lo, hi) in enumerate(ARM_POSITION_LIMITS):
        if ((q[:, j] < lo) | (q[:, j] > hi)).any():
            errs.append(f"팔 위치 한계 초과: joint index {j}")
            break
    if ((lift < LIFT_LIMITS[0]) | (lift > LIFT_LIMITS[1])).any():
        errs.append("lift 위치 한계 초과")
    if (np.abs(np.array([p["qd"] for p in pts])) > ARM_MAX_VEL * scale + 1e-9).any():
        errs.append(f"qd 한계 초과(> {ARM_MAX_VEL}×scale)")
    if (np.abs(np.array([p["lift_qd"] for p in pts])) > LIFT_MAX_VEL * scale + 1e-9).any():
        errs.append(f"lift_qd 한계 초과(> {LIFT_MAX_VEL}×scale)")
    dt_arr = np.diff(np.asarray(t, dtype=float))
    if len(dt_arr) and (dt_arr > 0).all():
        if (np.abs(np.diff(q, axis=0)) / dt_arr[:, None] > ARM_MAX_VEL * scale + 1e-9).any():
            errs.append(f"팔 속도 한계 초과(> {ARM_MAX_VEL}×scale)")
        if (np.abs(np.diff(lift)) / dt_arr > LIFT_MAX_VEL * scale + 1e-9).any():
            errs.append(f"lift 속도 한계 초과(> {LIFT_MAX_VEL}×scale)")
    if has_head:
        h = np.array([p["head"] for p in pts], dtype=float)
        for j, (lo, hi) in enumerate(HEAD_LIMITS):
            if ((h[:, j] < lo) | (h[:, j] > hi)).any():
                errs.append(f"head 위치 한계 초과: joint{j + 1}")
                break
        if len(dt_arr) and (dt_arr > 0).all():
            if (np.abs(np.diff(h, axis=0)) / dt_arr[:, None] > HEAD_MAX_VEL * scale + 1e-9).any():
                errs.append("head 속도 한계 초과")
        if (np.abs(np.array([p["head_qd"] for p in pts])) > HEAD_MAX_VEL * scale + 1e-9).any():
            errs.append("head_qd 한계 초과")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--time-scale", type=float, default=1.0, help="1.0 이상(감속 전용)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--record-dir", default=None)
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    if args.time_scale < 1.0:
        raise SystemExit(f"time_scale={args.time_scale} — 1.0 이상(감속 전용)만 허용")

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless})
    try:
        _run(args)
    finally:
        app.close()


def _contact_front_on_rear(handles, dt):
    """box_front↔box_rear 접촉(안착) — CONTACT_FILTER_ORDER 의 rear 열(3)."""
    import numpy as np
    view = handles.box_front_contact
    if view is None:
        return False
    fm = view.get_contact_force_matrix(dt=dt)
    fm = np.asarray(fm.numpy() if hasattr(fm, "numpy") else fm)
    fm = fm[0] if fm.ndim == 3 else fm.reshape(-1, 3)
    mags = np.linalg.norm(fm, axis=1)
    return bool(mags.shape[0] > 3 and mags[3] > 0.1)


def _run(args):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.utils.types import ArticulationAction
    from umi_verifier.config import load_config
    from umi_verifier.lift.jtc import CubicTrack, ToleranceChecker, quintic_profile
    from umi_verifier.sim.scene import build_scene
    from umi_verifier.types import JOINT_ORDER

    cfg = load_config(args.config)
    jc = cfg["jtc"]
    ctrl_dt = 1.0 / float(jc["control_rate_hz"])
    sub = int(jc["substeps"])
    dt = float(cfg["physics"]["dt"])
    if abs(dt * sub - ctrl_dt) > 1e-9:
        raise SystemExit(f"타이밍 커플링 위반: physics.dt({dt})×substeps({sub}) "
                         f"!= 1/control_rate({jc['control_rate_hz']})")
    render = not args.headless
    scale = float(args.time_scale)

    doc = json.loads(Path(args.traj).read_text())
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"스키마 불일치: {doc.get('schema')!r} (기대: {SCHEMA})")
    pts = doc["points"]
    eid = doc["episode"]
    has_head = "head" in pts[0]

    errs = _preflight(pts, has_head, scale)
    if errs:
        raise SystemExit("[mirror preflight 실패] " + "; ".join(errs))

    # ── 명령 트랙 구성 (실기 goal 과 동일: t×scale, qd/scale) ──────────────────
    t_wp = np.array([p["t"] for p in pts], dtype=float)
    t_wp = (t_wp - t_wp[0]) * scale
    names = list(JOINT_ORDER) + ["lift_joint"] + (HEAD_JOINTS if has_head else [])
    Q = np.hstack([np.array([p["q"] for p in pts], dtype=float),
                   np.array([[p["lift"]] for p in pts], dtype=float)]
                  + ([np.array([p["head"] for p in pts], dtype=float)] if has_head else []))
    QD = np.hstack([np.array([p["qd"] for p in pts], dtype=float),
                    np.array([[p["lift_qd"]] for p in pts], dtype=float)]
                   + ([np.array([p["head_qd"] for p in pts], dtype=float)] if has_head else [])) / scale
    track = CubicTrack(t_wp, Q, QD)
    D = Q.shape[1]
    path_tol = np.array([jc["path_tolerance_arm"]] * 14 + [jc["path_tolerance_lift"]]
                        + ([jc["path_tolerance_head"]] * 2 if has_head else []))
    goal_tol = np.array([jc["goal_tolerance_arm"]] * 14 + [jc["goal_tolerance_lift"]]
                        + ([jc["goal_tolerance_head"]] * 2 if has_head else []))
    checker = ToleranceChecker(names=names, path_tol=path_tol, goal_tol=goal_tol,
                               goal_time_s=float(jc["goal_time_s"]))

    # ── 씬 (물리 모드) ────────────────────────────────────────────────────────
    world = World(physics_dt=dt)
    handles = build_scene(world, cfg)
    dof_names = list(handles.robot.dof_names)
    lift_idx = dof_names.index("lift_joint")
    handles.locked_dof.pop(lift_idx, None)
    head_idx = [dof_names.index(j) for j in HEAD_JOINTS]
    if has_head:
        for i in head_idx:
            handles.locked_dof.pop(i, None)
    ctl_idx = np.concatenate([handles.arm_dof_indices, [lift_idx]]
                             + ([head_idx] if has_head else [])).astype(int)

    def apply(cmd, cmd_v):
        full = np.asarray(handles.robot.get_joint_positions(), dtype=float).copy()
        vfull = np.zeros_like(full)
        full[ctl_idx] = cmd
        vfull[ctl_idx] = cmd_v
        for i, v in handles.locked_dof.items():
            full[i] = v
        handles.robot.get_articulation_controller().apply_action(
            ArticulationAction(joint_positions=full, joint_velocities=vfull))

    def meas():
        return np.asarray(handles.robot.get_joint_positions(), dtype=float)[ctl_idx]

    recorder = None
    if args.record:
        from umi_verifier.sim.recorder import EpisodeRecorder
        rec_every = 5                                    # 100Hz/5 = 20fps 캡처
        rec_fps = float(jc["control_rate_hz"]) / rec_every
        rec_root = Path(args.record_dir) if args.record_dir else (Path(args.traj).parent / "video_mirror")
        recorder = EpisodeRecorder(cfg, rec_root, hz=rec_fps, source_hz=rec_fps)
        recorder.start(eid)

    report = {"episode": eid, "traj_file": str(args.traj), "time_scale": scale,
              "control_rate_hz": float(jc["control_rate_hz"]), "physics_dt": dt,
              "head_tracked": bool(has_head), "result": None,
              "abort": None, "tracking": {}, "goal_errors": {}, "box": {}}
    max_err = np.zeros(D)
    sum_sq = np.zeros(D)
    n_samp = 0

    def tick(cmd, cmd_v, k):
        """제어틱 1회: 타깃 인가 → sub×물리 → 오차 갱신 → path 위반 관절 반환."""
        nonlocal n_samp
        apply(cmd, cmd_v)
        for _ in range(sub):
            world.step(render=render)
        m = meas()
        err = np.abs(m - cmd)
        np.maximum(max_err, err, out=max_err)
        sum_sq[:] += err**2
        n_samp += 1
        if recorder and k % 5 == 0:
            recorder.capture()
        return checker.check_path(cmd, m)

    # ── setup 미러: lift → head → arm_l → arm_r 순차 quintic (실기 순서) ──────
    setup_groups = [("lift", np.array([14]), Q[0, 14:15])]
    if has_head:
        setup_groups.append(("head", np.array([15, 16]), Q[0, 15:17]))
    setup_groups += [("arm_l", np.arange(0, 7), Q[0, 0:7]),
                     ("arm_r", np.arange(7, 14), Q[0, 7:14])]
    hold = meas()
    k_global = 0
    for gname, gsl, gtarget in setup_groups:
        _, sq, sqd = quintic_profile(hold[gsl], gtarget, float(jc["setup_duration_s"]),
                                     float(jc["control_rate_hz"]))
        for r in range(sq.shape[0]):
            cmd = hold.copy()
            cmd_v = np.zeros(D)
            cmd[gsl] = sq[r]
            cmd_v[gsl] = sqd[r]
            tick(cmd, cmd_v, k_global)     # setup 은 tolerance 미적용(실기도 setup 은 무tolerance)
            k_global += 1
        hold[gsl] = gtarget
        print(f"[mirror] setup {gname} 완료", flush=True)

    # ── 본 실행: 100Hz cubic 샘플 + path tolerance (실기 abort 미러) ─────────
    max_err[:] = 0.0
    sum_sq[:] = 0.0
    n_samp = 0
    n_ticks = int(np.ceil(t_wp[-1] / ctrl_dt)) + 1
    abort = None
    for k in range(n_ticks):
        tq = min(k * ctrl_dt, t_wp[-1])
        cmd, cmd_v = track.sample(tq)
        viol = tick(cmd, cmd_v, k)
        if viol:
            m = meas()
            abort = {"t": round(tq, 3), "joints": viol,
                     "errors": {names[j]: round(float(abs(m[j] - cmd[j])), 4)
                                for j in range(D) if names[j] in viol}}
            print(f"[mirror] PATH TOLERANCE 위반 t={tq:.2f}s {viol} → abort(hold)", flush=True)
            break

    # ── settle + goal 판정 (goal_time 창) ────────────────────────────────────
    cmd_final, _ = track.sample(t_wp[-1])
    goal_fail = None
    if abort is None:
        n_goal_ticks = int(round(float(jc["goal_time_s"]) / ctrl_dt))
        for k in range(n_goal_ticks):
            tick(cmd_final, np.zeros(D), k)
            if not checker.check_goal(cmd_final, meas()):
                break
        goal_fail = checker.check_goal(cmd_final, meas()) or None
    else:
        hold_cmd = meas()                              # JTC abort 후 hold 유사 동작
        for k in range(int(round(1.0 / ctrl_dt))):
            tick(hold_cmd, np.zeros(D), k)

    settle_ticks = int(round(float(cfg["tier2"]["settle_time_s"]) / ctrl_dt))
    # abort 시 고정 hold — 실기 JTC abort 후 위치 핀과 동일(실측 추적으로 드리프트 금지)
    settle_cmd = hold_cmd if abort is not None else cmd_final
    for k in range(settle_ticks):                       # 박스 안정화 관찰
        tick(settle_cmd, np.zeros(D), k)

    # ── 리포트 ───────────────────────────────────────────────────────────────
    rms = np.sqrt(sum_sq / max(n_samp, 1))
    report["tracking"] = {names[j]: {"max": round(float(max_err[j]), 4),
                                     "rms": round(float(rms[j]), 4),
                                     "margin": round(float(max_err[j] / path_tol[j]), 3)}
                          for j in range(D)}
    if abort is not None:
        report["result"], report["abort"] = "path_abort", abort
    elif goal_fail:
        report["result"] = "goal_fail"
        m = meas()
        report["goal_errors"] = {n_: round(float(abs(m[names.index(n_)]
                                                     - cmd_final[names.index(n_)])), 4)
                                 for n_ in goal_fail}
    else:
        report["result"] = "success"
    bf_pos, _ = handles.box_front.get_world_pose()
    report["box"] = {"front_on_rear": _contact_front_on_rear(handles, dt),
                     "box_front_z": round(float(np.asarray(bf_pos, dtype=float)[2]), 4)}
    if recorder:
        recorder.finish()

    out_dir = Path(args.report_dir) if args.report_dir else Path(args.traj).parent
    p = out_dir / f"{eid}.mirror_report.json"
    p.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    worst = max((v["margin"] for v in report["tracking"].values()), default=0.0)
    print(f"[mirror] {eid}: result={report['result']} 최대 margin={worst:.2f} → {p}", flush=True)


if __name__ == "__main__":
    main()
