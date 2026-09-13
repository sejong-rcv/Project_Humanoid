"""Offline close-range left-wrist board planning from recorded new HOME/LOW state."""
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from igris_capture_control.dds import URDF_NAMES
from igris_capture_control.capture_session import detect_board

SOURCE = Path('/home/tjkim/Documents/Codex/2026-09-10/https-github-com-robrosinc-igris-c/outputs/igris_launcher/real-preflight/ik-candidate-21-20260910/trial-02/result.json')
OUT = ROOT/'artifacts/left_near_new_home_20260910'
MOVING = np.array(list(range(15, 22))+[29, 30])


def main():
    OUT.mkdir(exist_ok=True)
    source = json.loads(SOURCE.read_text())
    plan = json.loads((ROOT/'artifacts/install_cycle_left/plan.json').read_text())
    base = np.array(source['measurement_2s']['snapshot']['q'])
    home = np.array(source['home_completed']['snapshot']['q'])
    model = mujoco.MjModel.from_xml_path(plan['loaded_scene'])
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    data = mujoco.MjData(model)
    adr = np.array([model.joint(n).qposadr[0] for n in URDF_NAMES])
    bounds = np.array([model.joint(n).range for n in URDF_NAMES])
    bid = model.body('calibration_board').id
    cid = model.camera('d435_rgb').id
    fy = 240/np.tan(np.deg2rad(model.cam_fovy[cid]/2))
    corners_local = np.array([[-.01,-.01,-.0002],[.135,-.01,-.0002],
                              [.135,.185,-.0002],[-.01,.185,-.0002]])

    def fk(q):
        data.qpos[adr] = q
        mujoco.mj_forward(model, data)
        C = data.cam_xmat[cid].reshape(3,3)
        B = data.xmat[bid].reshape(3,3)
        position = data.xpos[bid]+B@np.array([.0625,.0875,-.0002])
        return C.T@(position-data.cam_xpos[cid]), C.T@B

    def visible(q):
        position, R = fk(q)
        C = data.cam_xmat[cid].reshape(3,3)
        B = data.xmat[bid].reshape(3,3)
        pts = (data.xpos[bid]+corners_local@B.T-data.cam_xpos[cid])@C
        uv = np.column_stack([320+fy*pts[:,0]/(-pts[:,2]),240-fy*pts[:,1]/(-pts[:,2])])
        cosine = float(np.dot(-R[:,2],-position/np.linalg.norm(position)))
        return dict(distance_m=float(np.linalg.norm(position)), center_camera_m=position.tolist(),
                    board_bbox_px=np.ptp(uv,axis=0).tolist(), corners_px=uv.tolist(),
                    frame_margin_px=float(min(uv[:,0].min(),uv[:,1].min(),640-uv[:,0].max(),480-uv[:,1].max())),
                    front_cosine=cosine)

    def clearance(a,b,steps=61):
        gap=.2; worst=None
        for u in np.linspace(0,1,steps):
            fk((1-u)*a+u*b)
            for x in plan['mounted_cad_ids']:
                for y in plan['obstacle_geom_ids']:
                    v=mujoco.mj_geomDistance(model,data,x,y,.2,None)
                    if v<gap:
                        gap=float(v);worst=dict(progress=float(u),part=model.geom(x).name,
                                               body=model.body(model.geom_bodyid[y]).name)
        return gap,worst

    seeds = [np.array(v['q']) for v in plan['captures']]+[base.copy()]
    lo=bounds[MOVING,0]+.03; hi=bounds[MOVING,1]-.03
    lo[-2:]=[-.18,-.18];hi[-2:]=[.18,.18]
    # Independent tilt directions provide useful orientation diversity for a later hand-eye solve.
    requests=[(-.04,0,.40,0,0,0),(.0,0,.40,12,0,0),(-.03,.025,.42,0,15,0),
              (-.03,-.025,.40,0,-15,0),(.025,.01,.44,-12,0,12),(-.06,0,.38,8,10,-12)]
    renderer=mujoco.Renderer(model,480,640)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
    options=mujoco.MjvOption();options.sitegroup[:]=0
    accepted=[];rejected=[]
    try:
        for index,(x,y,z,rx,ry,rz) in enumerate(requests):
            target=np.array([x,y,-z])
            desired=Rotation.from_euler('xyz',[rx,ry,rz],degrees=True).as_matrix()@np.diag([1,-1,-1])
            solutions=[]
            for seed in seeds:
                def residual(v):
                    q=base.copy();q[MOVING]=v
                    pos,R=fk(q)
                    gaps=[min(mujoco.mj_geomDistance(model,data,a,b,.04,None)
                              for b in plan['obstacle_geom_ids']) for a in plan['mounted_cad_ids']]
                    return np.r_[(pos-target)*15,
                                 .65*Rotation.from_matrix(desired.T@R).as_rotvec(),
                                 60*np.maximum(.018-np.array(gaps),0),
                                 .025*(v-seed[MOVING])]
                opt=least_squares(residual,np.clip(seed[MOVING],lo+1e-5,hi-1e-5),bounds=(lo,hi),max_nfev=180)
                q=base.copy();q[MOVING]=opt.x
                metric=visible(q)
                print('trial',index,'cost',round(float(np.linalg.norm(opt.fun)),3),
                      'distance',round(metric['distance_m'],3),'margin',round(metric['frame_margin_px'],1),
                      'cos',round(metric['front_cosine'],3),flush=True)
                if metric['frame_margin_px']<25 or metric['front_cosine']<.75 or not .32<metric['distance_m']<.48:
                    continue
                gap,worst=clearance(base,q)
                print('gap',gap,worst,flush=True)
                if gap<.01:continue
                renderer.update_scene(data,camera='d435_rgb',scene_option=options)
                im=renderer.render().copy()
                ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
                detected,annotated=detect_board(jpeg.tobytes())
                print('corners',detected['corner_count'],flush=True)
                if detected['corner_count']!=24:continue
                solutions.append((float(np.linalg.norm(opt.fun)),q,metric,gap,worst,im,annotated))
            if not solutions:
                rejected.append(index);print('no accepted solution',index,flush=True);continue
            _,q,metric,gap,worst,im,annotated=min(solutions,key=lambda v:v[0])
            ident=f'left_near_{len(accepted)+1:02d}'
            dest=OUT/ident;dest.mkdir(exist_ok=True)
            Image.fromarray(im).save(dest/'ego.png');(dest/'detected.jpg').write_bytes(annotated)
            duration=max(6.,float(1.875*np.max(np.abs(q-base))/.15))
            record=dict(id=ident,label=f'왼손 근거리 {len(accepted)+1} · {metric["distance_m"]*100:.0f} cm',
                        joints_rad=dict(zip(URDF_NAMES,q.tolist())),visibility=metric,
                        baseline_to_target_clearance_m=gap,worst=worst,duration_s=duration,
                        rendered_corners=24,hardware_approved=False)
            accepted.append(record);seeds.insert(0,q)
            print(ident,metric['distance_m'],metric['board_bbox_px'],gap,flush=True)
    finally:renderer.close()
    if not accepted:raise RuntimeError('No close-range candidate passed nominal screens')
    # Return to the recorded LOW reference between poses; evaluate cross-pose links too.
    transitions=[]
    for a,b in zip(accepted,accepted[1:]):
        qa=np.array([a['joints_rad'][n] for n in URDF_NAMES]);qb=np.array([b['joints_rad'][n] for n in URDF_NAMES])
        gap,worst=clearance(qa,qb)
        transitions.append(dict(start=a['id'],end=b['id'],gap_m=gap,worst=worst,passes=gap>=.01))
    reference=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   home_completed=source['home_completed'],low_after_2s=source['measurement_2s'],
                   joint_names=list(URDF_NAMES),home_measured_q=home.tolist(),planning_q=base.tolist(),
                   fixed_motor_target=source['fixed_motor_target'],not_current_live_state=True)
    (OUT/'reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    profile=dict(kind='OFFLINE_LEFT_NEAR_NEW_HOME',arm='left',reference=str(OUT/'reference.json'),
                 presets=accepted,transitions=transitions,failed_requests=rejected,
                 loaded_scene=plan['loaded_scene'],resolution=[640,480],camera_model='nominal fovy 42 deg',
                 wrist_link='l_wrist_connector',mount_geometry_verified=False,
                 hardware_commands_sent=0,dynamics_validated=False,
                 limitations=['Recorded HOME and post-LOW reference, not current live state',
                              'Nominal CAD camera and mount, not calibrated optical geometry',
                              'Discrete mounted CAD clearance only; whole-body collision not validated',
                              'No hardware execution, no torque/hoist dynamics simulation'])
    (OUT/'presets.json').write_text(json.dumps(profile,indent=2)+'\n')
    print('output',OUT,flush=True)


if __name__=='__main__':main()
