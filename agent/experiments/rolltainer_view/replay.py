"""Generate bounded kinematic RGB-D sequences and replay the shadow monitor.

Ground-truth poses are saved separately and used only for evaluation.
Use --replay-only to evaluate the saved sensor records without MuJoCo.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import numpy as np
from shadow import RGBDTracker, TemporalMonitor

HERE=Path(__file__).resolve().parent
OUT=HERE/'shadow_results'
CASES=['normal','head_motion','follow_hand','sliding','one_hand_remaining','occluded','depth_dropout']
FPS=10


def generate():
    import mujoco
    static=json.loads((HERE/'results/report.json').read_text())
    cfg=static['camera_prior']
    poses={f['phase']:f for f in static['frames'] if f['cart_front_x_m']==.2}
    m=mujoco.MjModel.from_xml_path(str(HERE/'results/scene.xml'))
    d=mujoco.MjData(m)
    render=mujoco.Renderer(m,360,640)
    option=mujoco.MjvOption(); option.geomgroup[:5]=1; option.geomgroup[5]=0
    cid=m.camera('ego').id
    fy=360/(2*np.tan(np.deg2rad(cfg['rgb_vertical_fov_deg']/2)))
    k=np.array([[fy,0,320],[0,fy,180],[0,0,1]])
    def joint_dict(phase):
        return {key:value for fit in poses[phase]['ik'].values() for key,value in fit['joints_rad'].items()}
    qa,qp,qc=[joint_dict(p) for p in ['approach','placed','hands_clear']]
    for case in CASES:
        rng=np.random.default_rng(909)
        frames=[]; depths=[]; transforms=[]; pad_poses=[]; truth=[]
        times=np.arange(49)/FPS
        for t in times:
            a=min(t/1.2,1.)
            release=np.clip((t-2.)/.8,0,1)
            box=(1-a)*np.array([.29,0,1.01])+a*np.array([.35,0,.89])
            if case=='follow_hand': box[1]+=.1*release
            if case=='sliding': box[0]+=.08*np.clip((t-2.3)/1.2,0,1)
            d.qpos[:]=m.qpos0
            for name in qp:
                value=(1-a)*qa[name]+a*qp[name] if t<2 else (1-release)*qp[name]+release*qc[name]
                if case=='one_hand_remaining' and t>=2 and name.startswith('l_'):
                    value=qp[name]
                d.qpos[m.jnt_qposadr[m.joint(name).id]]=value
            if case=='head_motion':
                for name,value in [('neck_yaw',.045*np.sin(2*t)),('neck_pitch',.035*np.sin(3*t))]:
                    d.qpos[m.jnt_qposadr[m.joint(name).id]]=value
            d.mocap_pos[m.body_mocapid[m.body('cart').id]]=[.2,0,0]
            d.mocap_pos[m.body_mocapid[m.body('target').id]]=box
            mujoco.mj_forward(m,d)
            render.update_scene(d,camera=cid,scene_option=option)
            rgb=render.render().copy()
            render.enable_depth_rendering()
            render.update_scene(d,camera=cid,scene_option=option)
            depth=render.render().copy()
            render.disable_depth_rendering()
            depth=np.round(depth,3).astype(np.float32)
            depth[rng.random(depth.shape)<.02]=0
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
            mask=(hsv[:,:,0]<10)&(hsv[:,:,1]>120)&(hsv[:,:,2]>55)
            if case=='depth_dropout' and t>=2.2:
                depth[mask]=0
            if case=='occluded' and t>=2.2:
                yy,xx=np.where(mask)
                if len(xx):
                    y1,y2=max(0,yy.min()-8),min(360,yy.max()+9)
                    x1,x2=max(0,xx.min()-8),min(640,xx.max()+9)
                    rgb[y1:y2,x1:x2]=[25,25,25]
                    depth[y1:y2,x1:x2]=0
            transform=np.eye(4)
            transform[:3,:3]=d.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1])
            transform[:3,3]=d.cam_xpos[cid]
            pads=[]
            for side in ['l','r']:
                b=d.body(side+'_wrist_connector')
                pad=np.eye(4); pad[:3,:3]=b.xmat.reshape(3,3)
                pad[:3,3]=b.xpos+pad[:3,:3]@np.array([0,0,-.1])
                pads.append(pad)
            frames.append(rgb); depths.append(depth); transforms.append(transform); pad_poses.append(pads)
            truth.append({'t':float(t),'box_center_m':box.tolist()})
        np.savez_compressed(OUT/(case+'.npz'),rgb=np.array(frames),depth=np.array(depths),
                            root_from_camera=np.array(transforms),pad_fk=np.array(pad_poses),t=times,K=k)
        (OUT/(case+'_truth.json')).write_text(json.dumps(truth,indent=2)+'\n')
        print('generated',case,flush=True)
    render.close()


def evaluate():
    summaries=[]; panel_rows=[]
    for case in CASES:
        data=np.load(OUT/(case+'.npz'))
        truth=json.loads((OUT/(case+'_truth.json')).read_text())
        tracker=RGBDTracker(data['K']); monitor=TemporalMonitor()
        traces=[]; frames=[]; errors=[]
        for i,t in enumerate(data['t']):
            rgb=data['rgb'][i].copy()
            obs=tracker.update(t,rgb,data['depth'][i],data['root_from_camera'][i],data['pad_fk'][i])
            decision=monitor.update(obs)
            traces.append({'observation':obs,'judgment':decision})
            if obs['valid']:
                errors.append(float(np.linalg.norm(np.array(obs['center_m'])-truth[i]['box_center_m'])*1000))
                x,y,w,h=obs['bbox_xywh']
                cv2.rectangle(rgb,(x,y),(x+w,y+h),(20,240,180),2)
            banner=np.full((85,640,3),25,dtype=np.uint8)
            cv2.putText(banner,f'SIM RGB-D | {case} | {t:.1f}s',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.62,(240,240,240),1)
            cv2.putText(banner,decision['decision'],(12,51),cv2.FONT_HERSHEY_SIMPLEX,.60,(70,240,200),1)
            cv2.putText(banner,'Proxy clamps / nominal camera / NO physical success claim',(12,74),cv2.FONT_HERSHEY_SIMPLEX,.44,(210,210,210),1)
            frames.append(np.vstack([banner,rgb]))
        # Even video height for yuv420p.
        frames=[np.pad(f,((0,1),(0,0),(0,0)),constant_values=25) for f in frames]
        raw=OUT/(case+'_raw.mp4')
        writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(640,446))
        if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
        for frame in frames:
            writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        writer.release()
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/(case+'.mp4'))],check=True)
        row=np.hstack([frames[12],frames[26],frames[-1]])
        panel_rows.append(row)
        cv2.imwrite(str(OUT/(case+'_sequence.jpg')),cv2.cvtColor(row,cv2.COLOR_RGB2BGR))
        positives=[x['judgment']['t'] for x in traces if x['judgment']['visual_completion_candidate']]
        stop=[x['judgment']['t'] for x in traces if x['judgment']['visual_stop_candidate']]
        summary={'case':case,'frames':len(traces),'valid_frames':sum(x['observation']['valid'] for x in traces),
                 'first_visual_stop_candidate_s':min(stop) if stop else None,
                 'first_visual_completion_candidate_s':min(positives) if positives else None,
                 'final_decision':traces[-1]['judgment']['decision'],
                 'center_error_mm_median':float(np.median(errors)) if errors else None,
                 'center_error_mm_max':max(errors) if errors else None,
                 'expected_completion_candidate':case in ['normal','head_motion'],
                 'check_passed':bool(positives)==(case in ['normal','head_motion'])}
        summaries.append(summary)
        (OUT/(case+'_trace.json')).write_text(json.dumps(traces,indent=2)+'\n')
        print(json.dumps(summary),flush=True)
    cv2.imwrite(str(OUT/'comparison.jpg'),cv2.cvtColor(np.vstack(panel_rows),cv2.COLOR_RGB2BGR))
    result={'kind':'SYNTHETIC_RGBD_SHADOW_EXPERIMENT','authority':'NONE','task_done_enabled':False,
            'tracking':'synthetic-color segmentation + causal nearest 3D association + known axis-aligned size gate',
            'input_boundary':'RGB, metric optical-Z depth, K, synchronized ideal camera/pad FK; no object poses or scenario labels',
            'sensor_perturbation':'1 mm quantization + 2% random invalid depth; not a RealSense noise model',
            'limitations':['Near-clipped nominal head shell inherited from static probe.','Ideal camera extrinsics and fixed root; moving pelvis or calibration errors not evaluated.','Color-specific segmentation and distinct synthetic target; real same-color stacks untested.','Axis-aligned box and horizontal support only; no full pose, tilt or footprint containment verification.','Kinematic scripted trajectories, no physical slip/contact simulation.','Visual candidates cannot confirm load transfer or contact release.','Small hand-authored development scenarios, not held-out generalization evidence.'],
            'cases':summaries,'all_checks_passed':all(s['check_passed'] for s in summaries)}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['all_checks_passed']: raise SystemExit(2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.replay_only: generate()
    evaluate()
