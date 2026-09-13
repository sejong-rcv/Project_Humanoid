"""Verify and visualize the new offline profile without opening DDS or services."""
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from igris_capture_control.capture_session import detect_board
from igris_capture_control.dds import URDF_NAMES

OUT=ROOT/'artifacts/left_near_new_home_20260910'
LAUNCHER=Path('/home/tjkim/Documents/Codex/2026-09-10/https-github-com-robrosinc-igris-c/outputs/igris_launcher')


def main():
    profile=json.loads((OUT/'presets.json').read_text()); ref=json.loads((OUT/'reference.json').read_text())
    old=json.loads((ROOT/'artifacts/install_cycle_left/plan.json').read_text())
    base=np.array(ref['planning_q']);moving=list(range(15,22))+[29,30];fixed=[i for i in range(31) if i not in moving]
    model=mujoco.MjModel.from_xml_path(profile['loaded_scene']);data=mujoco.MjData(model)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    adr=[model.joint(n).qposadr[0] for n in URDF_NAMES]
    limits=np.array([model.joint(n).range for n in URDF_NAMES])
    renderer=mujoco.Renderer(model,480,640);option=mujoco.MjvOption();option.sitegroup[:]=0
    cam=mujoco.MjvCamera();cam.lookat[:]=[.1,0,1.];cam.distance=2.5;cam.azimuth=225;cam.elevation=-14
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19)
    sys.path.insert(0,str(LAUNCHER));from calibration_executor import CalibrationExecutor,MemoryDriver
    config=json.loads((LAUNCHER/'real-preflight/web-reviewed-config.json').read_text())
    checks=[];frames=[]
    try:
        for p in profile['presets']:
            goal=np.array([p['joints_rad'][n] for n in URDF_NAMES])
            assert np.array_equal(base[fixed],goal[fixed])
            assert np.all(goal>=limits[:,0]) and np.all(goal<=limits[:,1])
            meta=dict(candidate=p['id'],joint_names=list(URDF_NAMES),start_q=base.tolist(),goal_q=goal.tolist(),
                      duration_s=p['duration_s'],min_board_clearance_m=p['baseline_to_target_clearance_m'],
                      joint_limit_margin_rad=float(np.min(np.minimum(np.minimum(base,goal)-limits[:,0],limits[:,1]-np.maximum(base,goal)))),
                      passes_geometry_screen=True,hardware_approved=False,planning_reference=str(OUT/'reference.json'))
            core=CalibrationExecutor(MemoryDriver(base.tolist()),config,OUT/p['id']/'executor_dry_validation')
            prepared=core.prepare(meta)
            assert prepared['phase']=='PREPARED' and not core.driver.live and prepared['published']==0
            data.qpos[adr]=goal;mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera='d435_rgb',scene_option=option);im=renderer.render().copy()
            _,buf=cv2.imencode('.jpg',cv2.cvtColor(im,cv2.COLOR_RGB2BGR));det,_=detect_board(buf.tobytes())
            assert det['corner_count']==24
            checks.append(dict(candidate=p['id'],detected_corners=det['corner_count'],fixed_joints_unchanged=True,
                               nominal_clearance_m=p['baseline_to_target_clearance_m'],executor_prepare_accepted=True,
                               dry_validation_plan_id=prepared['plan_id'],published=0))
            frames.append((p['id'],goal,p['duration_s']))
        # Also record old candidate's nominal 640x480 appearance at the new body reference.
        q=base.copy();q[moving]=np.array(old['captures'][0]['q'])[moving]
        data.qpos[adr]=q;mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera='d435_rgb',scene_option=option)
        oldim=renderer.render().copy();Image.fromarray(oldim).save(OUT/'old_candidate21_640.png')
        _,buf=cv2.imencode('.jpg',cv2.cvtColor(oldim,cv2.COLOR_RGB2BGR));old_detection,_=detect_board(buf.tobytes())
        # Kinematic movie: commanded interpolation only, explicitly not torque tracking evidence.
        sequence=[('새 HOME 이후 LOW 2초 실측 기준',base,2.)]+frames+[('LOW 기준 자세로 복귀 · 검토용',base,frames[-1][2])]
        fps=8;enc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24',
                                   '-video_size','1280x540','-framerate',str(fps),'-i','-','-an','-c:v','libx264',
                                   '-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'left_near_preview.mp4')],stdin=subprocess.PIPE)
        prior=base.copy();total=0
        try:
            for label,target,seconds in sequence:
                # Subsequent legs need only their actual delta at the same speed bound.
                duration=2. if label.startswith('새 HOME') else max(6.,float(1.875*np.max(abs(target-prior))/.15))
                for t in np.arange(0,duration+1/fps,1/fps):
                    u=min(t/duration,1);s=10*u**3-15*u**4+6*u**5
                    data.qpos[adr]=prior+s*(target-prior);mujoco.mj_forward(model,data)
                    canvas=Image.new('RGB',(1280,540),'white');draw=ImageDraw.Draw(canvas)
                    for col,camera in enumerate([cam,'d435_rgb']):
                        renderer.update_scene(data,camera=camera,scene_option=option)
                        canvas.paste(Image.fromarray(renderer.render().copy()),(col*640,30))
                    draw.text((12,4),label+'  |  '+f'{t:.1f}/{duration:.1f}s',font=font,fill='black')
                    draw.text((12,513),'기하 경로 미리보기 · 동역학/실기 아님 · 카메라·체결 좌표는 명목값',font=font,fill='black')
                    enc.stdin.write(np.asarray(canvas).tobytes());total+=1
                prior=target.copy()
        finally:enc.stdin.close();code=enc.wait()
        if code:raise RuntimeError('ffmpeg failed')
        report=dict(checks=checks,old_candidate_rendered_corners=old_detection['corner_count'],
                    actual_hardware_commands_this_verification=0,geometry_video_frames=total,video_fps=fps,
                    dynamics_validated=False,full_calibration_dataset=False)
        (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:renderer.close()


if __name__=='__main__':main()
