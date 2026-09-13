"""Small independent checks of the offline information-based calibration plan."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent))
from optimize_calibration_poses import (OUT, ROOT, Geometry, MeasurementModel,
    MOVING, FROZEN, URDF_NAMES, jacobian, inv, project, perturb, POINTS, SCALE)


def main():
    plan=json.loads((OUT/'optimized_plan.json').read_text())
    anchor=np.array(plan['reference']['anchor_command_q']);home=np.array(plan['reference']['home_low_start_q'])
    g=Geometry();model=MeasurementModel(g,anchor)
    qs=np.array([[p['joints_rad'][n] for n in URDF_NAMES] for p in plan['presets']])
    fs=np.array([model.fk(q) for q in qs]);zero=np.zeros(12)
    repeat=np.repeat(fs[:1],11,axis=0)
    assert np.linalg.matrix_rank(jacobian(lambda v:model.image(repeat,v),12),tol=1e-5)==6
    fullj=jacobian(lambda v:model.image(fs,v),12)
    assert np.linalg.matrix_rank(fullj,tol=1e-5)==12
    derivative_change=float(np.max(np.abs(fullj-jacobian(lambda v:model.image(fs,v),12,1e-5))))
    assert derivative_change<1e-5
    exact=model.image(fs,zero)
    fit=least_squares(lambda v:(model.image(fs,v)-exact).ravel(),np.random.default_rng(15).normal(0,1,12),
                      max_nfev=200,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    assert fit.success and np.max(np.abs(fit.fun))<1e-7 and np.max(np.abs(fit.x))<1e-5
    launcher=Path('/home/tjkim/Documents/Codex/2026-09-10/https-github-com-robrosinc-igris-c/outputs/igris_launcher')
    sys.path.insert(0,str(launcher))
    from calibration_executor import CalibrationExecutor,MemoryDriver
    config=json.loads((launcher/'real-preflight/web-reviewed-config.json').read_text())
    checks=[]
    for name,start in [('home_low',home),('anchor',anchor)]:
        for p,q in zip(plan['presets'],qs):
            assert np.array_equal(start[FROZEN],q[FROZEN])
            seg=g.segment(start,q);assert seg['passes']
            preview=dict(candidate=p['id'],joint_names=list(URDF_NAMES),start_q=start.tolist(),goal_q=q.tolist(),
                         duration_s=max(6.,float(1.875*np.max(np.abs(q-start))/.15)),
                         min_board_clearance_m=seg['minimum_gap_m'],passes_geometry_screen=True,
                         joint_limit_margin_rad=float(np.min(np.minimum(np.minimum(start,q)-g.limits[:,0],g.limits[:,1]-np.maximum(start,q)))))
            exe=CalibrationExecutor(MemoryDriver(start.tolist()),config,OUT/'dry_prepare'/name/p['id'])
            prepared=exe.prepare(preview)
            assert prepared['phase']=='PREPARED' and prepared['published']==0 and not exe.driver.live
            checks.append(dict(start=name,id=p['id'],clearance_m=seg['minimum_gap_m'],published=0))
    gaps=[]
    for a,b in zip(np.vstack([anchor,qs]),qs):
        seg=g.segment(a,b);assert seg['passes'];gaps.append(seg['minimum_gap_m'])
    # Also run the EXISTING two-mount solver through noisy corner -> PnP -> FK,
    # separately from the pixel estimator used in the design comparison.
    sys.path.insert(0,'/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view')
    from igris_ego_calib.core import solve
    old=json.loads((ROOT/'artifacts/left_near_expansion_20260910/presets.json').read_text())
    oldqs=np.array([[p['joints_rad'][n] for n in URDF_NAMES] for p in old['presets']])
    k=np.array([[model.focal,0,320],[0,model.focal,240],[0,0,1.]])
    existing={}
    for name,configs in [('previous_11',oldqs),('optimized_11',qs)]:
        rng=np.random.default_rng(632)
        truef=np.array([model.fk(q) for q in configs]);images=model.image(truef,zero)
        errors=[]
        for _ in range(30):
            noisy=configs.copy();noisy[:,MOVING]+=rng.normal(0,np.deg2rad(.1),(11,9))
            measuredf=np.array([model.fk(q) for q in noisy])
            pixels=images+rng.normal(0,1,images.shape);zs=[]
            for uv in pixels:
                ok,r,t=cv2.solvePnP(POINTS,uv,k,np.zeros(5),flags=cv2.SOLVEPNP_ITERATIVE)
                assert ok
                z=np.eye(4);z[:3,:3]=Rotation.from_rotvec(r.ravel()).as_matrix();z[:3,3]=t.ravel();zs.append(z)
            result=solve(measuredf,zs)
            e=inv(model.x)@result['T_head_camera']
            errors.append([1000*np.linalg.norm(e[:3,3]),np.rad2deg(Rotation.from_matrix(e[:3,:3]).magnitude())])
        errors=np.array(errors)
        existing[name]=dict(repeats=30,position_rmse_mm=float(np.sqrt(np.mean(errors[:,0]**2))),
                            rotation_rmse_deg=float(np.sqrt(np.mean(errors[:,1]**2))))
    assert existing['optimized_11']['position_rmse_mm']<existing['previous_11']['position_rmse_mm']
    assert existing['optimized_11']['rotation_rmse_deg']<existing['previous_11']['rotation_rmse_deg']
    report=dict(repeated_pose_rank=6,optimized_set_rank=12,finite_difference_change_max=derivative_change,
                noise_free_reprojection_max_px=float(np.max(np.abs(fit.fun))),
                executor_dry_checks=checks,minimum_ordered_path_clearance_m=min(gaps),
                existing_pnp_then_two_mount_solver=existing,
                commands_sent=0,physical_accuracy_verified=False)
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
