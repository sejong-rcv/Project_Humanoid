"""Generate modest variations around the command pose that produced real detections."""
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from igris_capture_control.dds import URDF_NAMES
from igris_capture_control.capture_session import detect_board

OUT=ROOT/'artifacts/left_near_expansion_20260910'
FEED=ROOT/'artifacts/current_mount_readonly/live_view_20260910_175440'
PLAN_SOURCE=FEED/'execution/89715d32b22b9333f87b1c9e1964e7dfa2aebefbe8f359b76c35179b61c37bc4.json'
CAPTURE_SOURCE=FEED/'captures/sample_20260910_232157_d142df6d/metadata.json'
MOVING=np.array(list(range(15,22))+[29,30])
FROZEN=np.array([i for i in range(31) if i not in MOVING])


class Geometry:
    def __init__(self):
        self.plan=json.loads((ROOT/'artifacts/install_cycle_left/plan.json').read_text())
        self.m=mujoco.MjModel.from_xml_path(self.plan['loaded_scene']);self.d=mujoco.MjData(self.m)
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        self.adr=[self.m.joint(n).qposadr[0] for n in URDF_NAMES]
        self.limits=np.array([self.m.joint(n).range for n in URDF_NAMES])
        self.board=self.m.body('calibration_board').id;self.cam=self.m.camera('d435_rgb').id
        self.fy=240/np.tan(np.deg2rad(self.m.cam_fovy[self.cam]/2))

    def fk(self,q):
        self.d.qpos[self.adr]=q;mujoco.mj_forward(self.m,self.d)
        C=self.d.cam_xmat[self.cam].reshape(3,3);B=self.d.xmat[self.board].reshape(3,3)
        pos=self.d.xpos[self.board]+B@np.array([.0625,.0875,-.0002])
        return C.T@(pos-self.d.cam_xpos[self.cam]),C.T@B

    def gap(self):
        result=[min((float(mujoco.mj_geomDistance(self.m,self.d,a,b,.1,None)),a,b)
                    for b in self.plan['obstacle_geom_ids']) for a in self.plan['mounted_cad_ids']]
        return min(result)

    def segment(self,a,b):
        gap=.1;worst=None
        for u in np.linspace(0,1,61):
            self.fk(a+(b-a)*u);v,x,y=self.gap()
            if v<gap:
                gap=v;worst=dict(progress=float(u),part=self.m.geom(x).name,
                                 body=self.m.body(self.m.geom_bodyid[y]).name)
        return dict(minimum_gap_m=gap,worst=worst,passes=gap>=.01,samples=61)

    def metric(self,q):
        pos,R=self.fk(q)
        local=np.array([[-.0725,-.0975,0],[.0725,-.0975,0],[.0725,.0975,0],[-.0725,.0975,0]])
        pts=pos+local@R.T;depth=-pts[:,2]
        uv=np.column_stack([320+self.fy*pts[:,0]/depth,240-self.fy*pts[:,1]/depth])
        return dict(distance_m=float(np.linalg.norm(pos)),center_camera_m=pos.tolist(),
                    bbox_px=np.ptp(uv,axis=0).tolist(),
                    frame_margin_px=float(min(uv.min(),640-uv[:,0].max(),480-uv[:,1].max())),
                    front_cosine=float(np.dot(-R[:,2],-pos/np.linalg.norm(pos))),depth_min_m=float(depth.min()))


def main():
    OUT.mkdir(exist_ok=True)
    source=json.loads(PLAN_SOURCE.read_text());captured=json.loads(CAPTURE_SOURCE.read_text())
    assert source['candidate']=='left_near_02' and captured['executed_candidate']=='left_near_02'
    anchor=np.array(source['goal_q']);home=np.array(source['start_q'])
    measured=np.array([captured['joints_rad'][n] for n in URDF_NAMES])
    g=Geometry();pos0,R0=g.fk(anchor);pos0=pos0.copy();R0=R0.copy()
    requests=[('tilt_x_plus','앞뒤 기울기 +8°',[0,0,0],[8,0,0],[0,0]),
              ('tilt_x_minus','앞뒤 기울기 −8°',[0,0,0],[-8,0,0],[0,0]),
              ('tilt_y_plus','좌우 기울기 +8°',[0,0,0],[0,8,0],[0,0]),
              ('tilt_y_minus','좌우 기울기 −8°',[0,0,0],[0,-8,0],[0,0]),
              ('roll_plus','화면 내 회전 +10°',[0,0,0],[0,0,10],[0,0]),
              ('roll_minus','화면 내 회전 −10°',[0,0,0],[0,0,-10],[0,0]),
              ('shift_left','화면 왼쪽 1 cm',[-.01,0,0],[0,0,0],[0,0]),
              ('shift_right','화면 오른쪽 1 cm',[.01,0,0],[0,0,0],[0,0]),
              ('shift_up','화면 위쪽 1 cm',[0,.01,0],[0,0,0],[0,0]),
              ('shift_down','화면 아래쪽 0.8 cm',[0,-.008,0],[0,0,0],[0,0]),
              ('neck_yaw','목 Yaw +3° · 보드 상대 위치 유지',[0,0,0],[4,-4,0],[3,0]),
              ('neck_pitch','목 Pitch −3° · 보드 상대 위치 유지',[0,0,0],[-4,4,0],[0,-3])]
    lo=np.maximum(g.limits[MOVING,0]+.025,anchor[MOVING]-.28)
    hi=np.minimum(g.limits[MOVING,1]-.025,anchor[MOVING]+.28)
    renderer=mujoco.Renderer(g.m,480,640);options=mujoco.MjvOption();options.sitegroup[:]=0
    rows=[];failures=[];tiles=[]
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19)
    try:
        for index,(suffix,label,offset,angles,neck) in enumerate(requests):
            target=pos0+np.array(offset);orientation=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()@R0
            neckgoal=anchor[29:31]+np.deg2rad(neck)
            def residual(v):
                q=anchor.copy();q[MOVING]=v;p,R=g.fk(q);gap,_,_=g.gap()
                return np.r_[(p-target)*24,Rotation.from_matrix(orientation.T@R).as_rotvec(),
                             max(.016-gap,0)*75,(v[-2:]-neckgoal)*2,.08*(v-anchor[MOVING])]
            opt=least_squares(residual,anchor[MOVING],bounds=(lo,hi),max_nfev=160)
            q=anchor.copy();q[MOVING]=opt.x
            metric=g.metric(q);segment=g.segment(anchor,q);home_segment=g.segment(home,q)
            p,R=g.fk(q)
            orientation_error=float(np.linalg.norm(Rotation.from_matrix(orientation.T@R).as_rotvec()))
            position_error=float(np.linalg.norm(p-target))
            renderer.update_scene(g.d,camera='d435_rgb',scene_option=options)
            rgb=renderer.render().copy();_,raw=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            det,annotated=detect_board(raw.tobytes())
            accepted=(segment['passes'] and home_segment['passes'] and det['corner_count']==24 and
                      .36<metric['distance_m']<.405 and metric['frame_margin_px']>=28 and
                      metric['front_cosine']>=.8 and position_error<.008 and orientation_error<np.deg2rad(5))
            print(index,suffix,'ok',accepted,'distance',round(metric['distance_m'],3),'gap',round(segment['minimum_gap_m'],4),'corners',det['corner_count'],'margin',round(metric['frame_margin_px'],1),flush=True)
            if not accepted:
                failures.append(dict(request=suffix,metric=metric,segment=segment,home_segment=home_segment,
                                     corners=det['corner_count'],position_error_m=position_error,orientation_error_deg=float(np.rad2deg(orientation_error))))
                continue
            ident=f'left_38_{index+1:02d}_{suffix}'
            dest=OUT/ident;dest.mkdir(exist_ok=True)
            (dest/'detected.jpg').write_bytes(annotated);Image.fromarray(rgb).save(dest/'ego.png')
            relative=Rotation.from_matrix(R@R0.T).as_rotvec()
            record=dict(id=ident,label='38 cm · '+label,joints_rad=dict(zip(URDF_NAMES,q.tolist())),
                        visibility=metric,anchor_to_target=segment,home_to_target=home_segment,
                        requested_rotation_deg=angles,actual_rotation_vector_deg=np.rad2deg(relative).tolist(),
                        achieved_shift_camera_m=(p-pos0).tolist(),rendered_corners=24,
                        split='validation' if index in (3,9) else 'train',
                        duration_from_anchor_s=max(6.,float(1.875*np.max(np.abs(q-anchor))/.15)),
                        duration_from_home_s=max(6.,float(1.875*np.max(np.abs(q-home))/.15)),hardware_approved=False)
            rows.append(record)
            tile=Image.new('RGB',(320,284),'white');tile.paste(Image.open(dest/'detected.jpg').resize((320,240)),(0,44))
            draw=ImageDraw.Draw(tile);draw.text((6,2),f'{index+1:02d} {label.split(" · ")[0]}',font=font,fill='black')
            draw.text((6,23),f'{metric["distance_m"]*100:.1f} cm · 24/24',font=font,fill='black');tiles.append(tile)
    finally:renderer.close()
    if len(rows)<6:raise RuntimeError(f'Only {len(rows)} candidates passed; inspect failures before publishing')
    transitions=[]
    for a,b in zip(rows,rows[1:]):
        qa=np.array([a['joints_rad'][n] for n in URDF_NAMES]);qb=np.array([b['joints_rad'][n] for n in URDF_NAMES])
        transitions.append(dict(start=a['id'],end=b['id'],**g.segment(qa,qb)))
    contact=Image.new('RGB',(4*320,((len(tiles)+3)//4)*284),(230,235,230))
    for i,tile in enumerate(tiles):contact.paste(tile,((i%4)*320,(i//4)*284))
    contact.save(OUT/'contact_sheet.jpg',quality=95)
    reference=dict(anchor_plan=str(PLAN_SOURCE),anchor_plan_sha256=hashlib.sha256(PLAN_SOURCE.read_bytes()).hexdigest(),
                   capture=str(CAPTURE_SOURCE),capture_sha256=hashlib.sha256(CAPTURE_SOURCE.read_bytes()).hexdigest(),
                   captured_corners=captured['detection']['corner_count'],anchor_command_q=anchor.tolist(),
                   successful_measured_q=measured.tolist(),command_minus_measured_rad=(anchor-measured).tolist(),
                   home_low_start_q=home.tolist(),nominal_anchor_visibility=g.metric(anchor),
                   note='Variants of successful command, not a conversion of measured q to new hold commands; nominal distance')
    (OUT/'reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    report=dict(kind='LEFT_38CM_LOCAL_VARIANTS',arm='left',reference=str(OUT/'reference.json'),
                presets=rows,transitions=transitions,rejected=failures,joint_names=list(URDF_NAMES),
                loaded_scene=g.plan['loaded_scene'],resolution=[640,480],commands_sent=0,
                dynamics_validated=False,mount_geometry_verified=False,
                plan_order=[p['id'] for p in rows],automatic_execution=False,
                limitations=['Additional detections are rendered, not physical measurements',
                             'Nominal geometry; 61 configurations, mounted CAD vs robot only',
                             'Successful measured pose has MIT residual; no gain or offset compensation added',
                             'New HOME/LOW must be measured again before execution; frozen motor targets preserved by existing executor'])
    (OUT/'presets.json').write_text(json.dumps(report,indent=2)+'\n')
    print('accepted',len(rows),'output',OUT,flush=True)


if __name__=='__main__':main()
