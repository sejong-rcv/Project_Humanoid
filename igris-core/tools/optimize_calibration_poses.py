"""Offline experiment: minimize camera-mount uncertainty with unknown wrist mount.

F_i Y = X Z_i. X=head<-camera, Y=wrist<-board. The objective is
logdet of camera information after marginalizing Y (Schur complement).
This plans measured configurations; command tracking and physical accuracy
are not implied. No DDS publisher, web mutation, or hardware execution.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expand_left_near import Geometry, MOVING, FROZEN, ROOT, URDF_NAMES, detect_board

OUT = ROOT / 'artifacts/left_calibration_information_20260910'
REVIEWED_CONFIG = Path('/home/tjkim/Documents/Codex/2026-09-10/https-github-com-robrosinc-igris-c/outputs/igris_launcher/real-preflight/web-reviewed-config.json')
SCALE = np.array([.01] * 3 + [np.deg2rad(1)] * 3)
POINTS = np.array([[x*.025, y*.025, -.0002] for y in range(1, 7) for x in range(1, 5)])


def tf(r, t):
    a = np.eye(4); a[:3, :3] = r; a[:3, 3] = t
    return a


def inv(a):
    return tf(a[:3, :3].T, -a[:3, :3].T @ a[:3, 3])


def perturb(a, v):
    # Right local chart: translation in parent transform's local axes, radians.
    return a @ tf(Rotation.from_rotvec(v[3:]*SCALE[3:]).as_matrix(), v[:3]*SCALE[:3])


def project(f, x, y, focal):
    z = inv(x) @ f @ y
    p = np.einsum('nij,kj->nki', z[:, :3, :3], POINTS) + z[:, None, :3, 3]
    return p[:, :, :2] / p[:, :, 2:] * focal + [320, 240]


def jacobian(fun, n, step=1e-4):
    eye = np.eye(n)*step
    return np.column_stack([(fun(e)-fun(-e)).ravel()/(2*step) for e in eye])


class MeasurementModel:
    def __init__(self, g, anchor):
        self.g = g
        g.fk(anchor)
        self.head = int(g.m.cam_bodyid[g.cam])
        self.wrist = g.m.body('l_wrist_connector').id
        h, w, b = [self.body(i) for i in (self.head, self.wrist, g.board)]
        c = tf(g.d.cam_xmat[g.cam].reshape(3, 3) @ np.diag([1, -1, -1]), g.d.cam_xpos[g.cam])
        self.x = inv(h) @ c; self.y = inv(w) @ b
        self.focal = g.fy

    def body(self, i):
        return tf(self.g.d.xmat[i].reshape(3, 3), self.g.d.xpos[i])

    def fk(self, q):
        self.g.fk(q)
        return inv(self.body(self.head)) @ self.body(self.wrist)

    def image(self, f, v):
        return project(f, perturb(self.x, v[:6]), perturb(self.y, v[6:]), self.focal)

    def information(self, q, sigma_joint_deg=.1):
        f = self.fk(q)[None]
        j = jacobian(lambda v: self.image(f, v), 12)
        # 1 px corner noise; joint noise is per-pose, correlated across corners.
        def joint_image(v):
            qq = q.copy(); qq[MOVING] += v
            return project(self.fk(qq)[None], self.x, self.y, self.focal)
        jq = jacobian(joint_image, len(MOVING), 1e-5)
        cov = np.eye(48) + jq @ jq.T * np.deg2rad(sigma_joint_deg)**2
        return j.T @ np.linalg.solve(cov, j), j.T @ j


def camera_information(info):
    a, b, c = info[:6, :6], info[:6, 6:], info[6:, 6:]
    s = a - b @ np.linalg.solve(c, b.T)
    return (s+s.T)/2


def score(info, regularizer=0.):
    eig = np.linalg.eigvalsh(camera_information(info + regularizer*np.eye(12)))
    if eig[0] <= 1e-10:
        return -1e100
    return float(np.log(eig).sum())


def uncertainty(info):
    s = camera_information(info)
    eig = np.linalg.eigvalsh(s)
    if eig[0] <= 1e-10:
        raise ValueError('Camera parameters are unobservable')
    cov = np.diag(SCALE) @ np.linalg.inv(s) @ np.diag(SCALE)
    return dict(position_rms_mm=float(1000*np.sqrt(np.trace(cov[:3, :3]))),
                rotation_rms_deg=float(np.rad2deg(np.sqrt(np.trace(cov[3:, 3:])))),
                position_axis_std_mm=(1000*np.sqrt(np.diag(cov)[:3])).tolist(),
                rotation_axis_std_deg=np.rad2deg(np.sqrt(np.diag(cov)[3:])).tolist(),
                scaled_information_eigenvalues=eig.tolist(), logdet=float(np.log(eig).sum()),
                covariance_local_m_rad=cov.tolist())


def select(infos, budget, baseline):
    # Start with fair baseline; greedy init has a numerical prior ONLY until
    # enough views exist. All exchange decisions and reported metrics have NO prior.
    chosen = []
    total = np.zeros((12, 12))
    for _ in range(budget):
        i = max((i for i in range(len(infos)) if i not in chosen),
                key=lambda i: score(total+infos[i], 1e-8))
        chosen.append(i); total += infos[i]
    if score(np.sum(infos[baseline], axis=0)) > score(total):
        chosen = list(baseline); total = np.sum(infos[chosen], axis=0)
    for _ in range(5):
        changed = False
        for k in range(budget):
            without = total-infos[chosen[k]]
            old = score(total)
            best = max((i for i in range(len(infos)) if i not in chosen or i == chosen[k]),
                       key=lambda i: score(without+infos[i]))
            if score(without+infos[best]) > old+1e-8:
                total = without+infos[best]; chosen[k] = best; changed = True
        if not changed: break
    return chosen


def build_pool(g, model, anchor, home, count):
    source = json.loads((ROOT/'artifacts/left_near_expansion_20260910/presets.json').read_text())
    rows = []
    for p in source['presets']:
        q = np.array([p['joints_rad'][n] for n in URDF_NAMES])
        rows.append(dict(source_id=p['id'], q=q.tolist(), visibility=g.metric(q),
                         anchor_to_target=g.segment(anchor,q), home_to_target=g.segment(home,q)))
    rng = np.random.default_rng(3811)
    p0, r0 = g.fk(anchor); p0=p0.copy(); r0=r0.copy()
    lo=np.maximum(g.limits[MOVING,0]+.025,anchor[MOVING]-.65)
    hi=np.minimum(g.limits[MOVING,1]-.025,anchor[MOVING]+.65)
    lo[-2:]=np.maximum(lo[-2:],anchor[-2:]-.22)
    hi[-2:]=np.minimum(hi[-2:],anchor[-2:]+.22)
    for i in range(count):
        angles=rng.uniform([-28,-28,-38],[28,28,38])
        shift=rng.uniform([-.018,-.018,-.004],[.022,.018,.010])
        target=p0+shift
        desired=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()@r0
        neck=anchor[-2:]+rng.uniform(-.18,.18,2)
        def residual(v):
            q=anchor.copy();q[MOVING]=v;p,r=g.fk(q);gap,_,_=g.gap()
            return np.r_[24*(p-target), Rotation.from_matrix(desired.T@r).as_rotvec(),
                         75*max(.017-gap,0), .7*(v[-2:]-neck), .025*(v-anchor[MOVING])]
        opt=least_squares(residual,np.clip(anchor[MOVING],lo,hi),bounds=(lo,hi),max_nfev=100)
        q=anchor.copy();q[MOVING]=opt.x;v=g.metric(q)
        if not (.365<=v['distance_m']<=.390 and v['frame_margin_px']>=25 and v['front_cosine']>=.80):continue
        seg=g.segment(anchor,q)
        if not seg['passes']:continue
        hseg=g.segment(home,q)
        if not hseg['passes']:continue
        if min(np.linalg.norm(q-np.array(r['q'])) for r in rows)<.025:continue
        rows.append(dict(source_id=f'search_{i:03d}',q=q.tolist(),visibility=v,
                         anchor_to_target=seg,home_to_target=hseg))
        if i%10==0:print('search',i,'feasible',len(rows),flush=True)
    renderer=mujoco.Renderer(g.m,480,640);options=mujoco.MjvOption();options.sitegroup[:]=0
    kept=[]
    try:
        for row in rows:
            q=np.array(row['q']);g.fk(q)
            renderer.update_scene(g.d,camera='d435_rgb',scene_option=options)
            rgb=renderer.render().copy();_,raw=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            det,annotated=detect_board(raw.tobytes())
            if det['corner_count']!=24:
                if row['source_id'].startswith('left_38'):raise ValueError('Baseline render detection changed')
                continue
            info,pixel=model.information(q)
            row.update(information=info.tolist(),pixel_information=pixel.tolist(),rendered_corners=24)
            (OUT/(row['source_id']+'.jpg')).write_bytes(annotated)
            kept.append(row)
    finally:renderer.close()
    return kept


def monte_carlo(model, qs, repeats, sigma_joint_deg):
    rng=np.random.default_rng(1081)
    qs=np.asarray(qs);fs=np.array([model.fk(q) for q in qs])
    nominal=model.image(fs,np.zeros(12))
    # GLS weights match correlated measurement noise used by the objective.
    whiten=[]
    for q in qs:
        def image(v):
            qq=q.copy();qq[MOVING]+=v
            return project(model.fk(qq)[None],model.x,model.y,model.focal)
        jq=jacobian(image,len(MOVING),1e-5)
        cov=np.eye(48)+jq@jq.T*np.deg2rad(sigma_joint_deg)**2
        whiten.append(np.linalg.inv(np.linalg.cholesky(cov)))
    whiten=np.array(whiten)
    errors=[]; failures=0
    for _ in range(repeats):
        noise=rng.normal(0,np.deg2rad(sigma_joint_deg),(len(qs),len(MOVING)))
        noisyq=qs.copy();noisyq[:,MOVING]+=noise
        fnoisy=np.array([model.fk(q) for q in noisyq])
        observed=nominal+rng.normal(0,1,nominal.shape)
        def residual(v):
            r=(model.image(fnoisy,v)-observed).reshape(len(qs),48)
            return np.einsum('nij,nj->ni',whiten,r).ravel()
        fit=least_squares(residual,rng.normal(0,.3,12),max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        if not fit.success:failures+=1
        errors.append([float(1000*np.linalg.norm(fit.x[:3]*SCALE[:3])),
                       float(np.rad2deg(np.linalg.norm(fit.x[3:6]*SCALE[3:])) )])
    errors=np.array(errors)
    return dict(repeats=repeats,failed_fits=failures,joint_noise_deg=sigma_joint_deg,corner_noise_px=1,
                position_rmse_mm=float(np.sqrt(np.mean(errors[:,0]**2))),
                rotation_rmse_deg=float(np.sqrt(np.mean(errors[:,1]**2))),
                position_p95_mm=float(np.percentile(errors[:,0],95)),
                rotation_p95_deg=float(np.percentile(errors[:,1],95)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--search-count',type=int,default=120)
    ap.add_argument('--reuse-pool',action='store_true');ap.add_argument('--repeats',type=int,default=100)
    args=ap.parse_args();OUT.mkdir(exist_ok=True)
    ref=json.loads((ROOT/'artifacts/left_near_expansion_20260910/reference.json').read_text())
    anchor=np.array(ref['anchor_command_q']);home=np.array(ref['home_low_start_q'])
    g=Geometry()
    reviewed=json.loads(REVIEWED_CONFIG.read_text())
    assert reviewed['joint_names']==list(URDF_NAMES)
    bounds=np.array(reviewed['joint_limits'])
    g.limits[:,0]=np.maximum(g.limits[:,0],bounds[:,0])
    g.limits[:,1]=np.minimum(g.limits[:,1],bounds[:,1])
    assert np.all(home>=g.limits[:,0]) and np.all(home<=g.limits[:,1])
    model=MeasurementModel(g,anchor)
    # Independent frame consistency and single-view gauge checks.
    f=model.fk(anchor);z=inv(model.x)@f@model.y
    p,r=g.fk(anchor);cv=np.diag([1,-1,-1])
    assert np.allclose(z[:3,:3],cv@r,atol=1e-10)
    assert np.allclose(z[:3,:3]@np.array([.0625,.0875,-.0002])+z[:3,3],cv@p,atol=1e-10)
    j=jacobian(lambda v:model.image(f[None],v),12)
    assert np.linalg.matrix_rank(j,tol=1e-5)==6, 'One pose must leave a six dimensional gauge'
    poolpath=OUT/'search_pool.json'
    rows=json.loads(poolpath.read_text()) if args.reuse_pool else build_pool(g,model,anchor,home,args.search_count)
    rows=[r for r in rows if np.all(np.array(r['q'])>=g.limits[:,0]) and np.all(np.array(r['q'])<=g.limits[:,1])]
    assert all(r['source_id'].startswith('left_38') for r in rows[:11])
    poolpath.write_text(json.dumps(rows,indent=2)+'\n')
    infos=np.array([r['information'] for r in rows]);pixels=np.array([r['pixel_information'] for r in rows])
    baseline=list(range(11));chosen=select(infos,11,baseline)
    assert len(set(chosen))==11
    assert score(infos[chosen].sum(axis=0))>score(infos[baseline].sum(axis=0))
    comparisons={}
    for name,indices in [('previous_11',baseline),('optimized_11',chosen)]:
        qs=[rows[i]['q'] for i in indices]
        comparisons[name]=dict(pixel_only=uncertainty(pixels[indices].sum(axis=0)),
            pixel_and_joint=uncertainty(infos[indices].sum(axis=0)),
            monte_carlo=monte_carlo(model,qs,args.repeats,.1))
        print(name,comparisons[name],flush=True)
    # Find a route with screened direct transitions; never silently pass through
    # an unscreened short-cut just because both endpoints are individually valid.
    paths={}
    for a in [-1]+chosen:
        for b in chosen:
            if a==b:continue
            if (b,a) in paths:paths[a,b]=paths[b,a];continue
            paths[a,b]=g.segment(anchor if a==-1 else np.array(rows[a]['q']),np.array(rows[b]['q']))
    def route(a,remaining):
        if not remaining:return []
        current=anchor if a==-1 else np.array(rows[a]['q'])
        choices=sorted(remaining,key=lambda b:np.linalg.norm(np.array(rows[b]['q'])[MOVING]-current[MOVING]))
        for b in choices:
            if not paths[a,b]['passes']:continue
            tail=route(b,[v for v in remaining if v!=b])
            if tail is not None:return [b]+tail
        return None
    ordered=route(-1,chosen)
    if ordered is None:raise ValueError('No screened direct route for selected poses')
    transitions=[dict(start='anchor' if a==-1 else rows[a]['source_id'],
                      end=rows[b]['source_id'],direct=paths[a,b],via_anchor=False)
                 for a,b in zip([-1]+ordered,ordered)]
    presets=[];tiles=[]
    for k,i in enumerate(ordered):
        r=rows[i];q=np.array(r['q']);assert np.array_equal(q[FROZEN],anchor[FROZEN])
        item=dict(id=f'left_info_{k+1:02d}',label=f'보정 촬영 {k+1:02d} · {r["visibility"]["distance_m"]*100:.1f} cm',
                  joints_rad=dict(zip(URDF_NAMES,q.tolist())),visibility=r['visibility'],
                  anchor_to_target=r['anchor_to_target'],home_to_target=r['home_to_target'],
                  source_id=r['source_id'],rendered_corners=24,hardware_approved=False,
                  duration_from_anchor_s=max(6.,float(1.875*np.max(np.abs(q-anchor))/.15)),
                  duration_from_home_s=max(6.,float(1.875*np.max(np.abs(q-home))/.15)))
        presets.append(item)
        tile=Image.new('RGB',(320,266),'white');tile.paste(Image.open(OUT/(r['source_id']+'.jpg')).resize((320,240)),(0,26))
        ImageDraw.Draw(tile).text((6,7),f'{item["id"]} | {r["visibility"]["distance_m"]*100:.1f} cm',fill='black')
        tiles.append(tile)
    sheet=Image.new('RGB',(1280,798),(230,232,235))
    for i,t in enumerate(tiles):sheet.paste(t,((i%4)*320,(i//4)*266))
    sheet.save(OUT/'selected_views.jpg')
    report=dict(kind='CAMERA_MARGINAL_INFORMATION_DESIGN',presets=presets,comparisons=comparisons,
        transitions=transitions,search_count=args.search_count,feasible_count=len(rows),budget=11,
        objective='Maximize logdet Schur-complement information for X; Y unknown, no reported prior',
        model='pixel projection of 24 ChArUco corners, F_i Y = X Z_i',
        parameter_chart='right perturbation [tx,ty,tz,rx,ry,rz], 10mm and 1deg scaling',
        design_noise=dict(corner_px=1,joint_deg=.1,independent_between_poses=True),
        nominal_T_head_camera=model.x.tolist(),nominal_T_wrist_board=model.y.tolist(),
        nominal_focal_px=model.focal,reference=ref,joint_names=list(URDF_NAMES),
        reviewed_joint_limits=g.limits.tolist(),reviewed_config=str(REVIEWED_CONFIG),
        commands_sent=0,automatic_execution=False,valid_for_calibration=False,
        frame_consistency_passed=True,single_pose_jacobian_rank=6,
        limitations=['Nominal factory/mount model; actual RGB intrinsics not loaded',
            'Noise assumptions are illustrative; systematic FK/mount/intrinsics/time errors excluded',
            'A successful 38cm detection does not establish detection at all tilted poses',
            '61-point mounted-CAD path screen only, not whole-body continuous collision or dynamics',
            'Joint noise means measurement/model error, not MIT target tracking error',
            'Global optimum not established; finite feasible search and exchange optimization',
            'Planning sends no robot commands; measured LOW start required for execution'])
    (OUT/'optimized_plan.json').write_text(json.dumps(report,indent=2)+'\n')
    print('output',OUT,'feasible',len(rows),'selected',chosen,flush=True)


if __name__=='__main__':main()
