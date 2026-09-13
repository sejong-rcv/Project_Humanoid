"""Render measured MuJoCo motion and verify ChArUco detection at capture hold."""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,'/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view')
from igris_capture_control.dds import URDF_NAMES
from igris_ego_calib.vision import BoardDetector


def main():
    out=ROOT/'artifacts/capture_sim_default'
    manifest=json.loads((out/'scene_manifest.json').read_text())
    result=json.loads((out/'simulation_result.json').read_text())
    trace=np.load(out/'motion_trace.npz')['trace']
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
    adr=np.array([m.joint(n).qposadr[0] for n in URDF_NAMES])
    renderer=mujoco.Renderer(m,720,1280)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0.,0.,1.05]
    camera.distance=1.8;camera.azimuth=135;camera.elevation=-15
    options=mujoco.MjvOption();options.sitegroup[:]=0
    def views(q):
        d.qpos[adr]=q;mujoco.mj_forward(m,d)
        renderer.update_scene(d,camera=camera,scene_option=options);external=renderer.render().copy()
        renderer.update_scene(d,camera='d435_rgb',scene_option=options);ego=renderer.render().copy()
        return external,ego
    capture_time=result['endpoints'][0]['time_s']
    idx=int(np.argmin(abs(trace[:,0]-capture_time)))
    external,ego=views(trace[idx,1:32])
    cv2.imwrite(str(out/'capture_external.png'),cv2.cvtColor(external,cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out/'capture_ego.png'),cv2.cvtColor(ego,cv2.COLOR_RGB2BGR))
    detector=BoardDetector(manifest['board_spec'],dict(model='opencv_pinhole',image_width=1280,image_height=720,
                            K=manifest['K'],distortion=[0.]*5))
    detection=detector.detect(ego)
    print('DETECTION_TYPE',type(detection).__name__,flush=True)
    # Exact solid intersection verifies the convex-hull warning in zero HOME.
    external_zero,ego_zero=views(np.zeros(31))
    cv2.imwrite(str(out/'zero_home_interference.png'),cv2.cvtColor(external_zero,cv2.COLOR_RGB2BGR))
    inter=[]
    gi=next(i for i in range(m.ngeom) if m.geom_bodyid[i]==m.body('r_upper_leg').id)
    mi=m.geom_dataid[gi];va,nv=m.mesh_vertadr[mi],m.mesh_vertnum[mi];fa,nf=m.mesh_faceadr[mi],m.mesh_facenum[mi]
    vertices=m.mesh_vert[va:va+nv]@d.geom_xmat[gi].reshape(3,3).T+d.geom_xpos[gi]
    leg=trimesh.Trimesh(vertices,m.mesh_face[fa:fa+nf],process=True)
    wrist=m.body('r_wrist_connector').id
    for part in ('integrated_mount','printed_backing'):
        shape=trimesh.load_mesh(out/(part+'_wrist.obj'))
        T=np.eye(4);T[:3,:3]=d.xmat[wrist].reshape(3,3);T[:3,3]=d.xpos[wrist];shape.apply_transform(T)
        overlap=trimesh.boolean.intersection([leg,shape],engine='manifold')
        inter.append(dict(part=part,body='r_upper_leg',intersection_volume_mm3=float(overlap.volume*1e9)))
    report=dict(kind='MEASURED_SIM_REPLAY_CAMERA_CHECK',zero_home_exact_intersections=inter,
                simulated_camera_only=True,physical_camera_validated=False)
    if hasattr(detection,'__dict__'):
        report['detection']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in vars(detection).items()}
    elif isinstance(detection,dict):
        report['detection']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in detection.items()}
    else:report['detection']=str(detection)
    (out/'camera_and_collision_check.json').write_text(json.dumps(report,indent=2)+'\n')
    process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24',
        '-video_size','1280x400','-framerate','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(out/'capture_round_trip.mp4')],stdin=subprocess.PIPE)
    try:
        for t in np.arange(0,trace[-1,0],.05):
            row=trace[np.argmin(abs(trace[:,0]-t))]
            ext,ego=views(row[1:32])
            image=np.full((400,1280,3),245,np.uint8)
            image[40:,:640]=cv2.resize(ext,(640,360))
            image[40:,640:]=cv2.resize(ego,(640,360))
            text=f'SIM measured motion | t={t:05.2f}s | {manifest["selected"]["id"]} | DDS not used'
            cv2.putText(image,text,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.58,(30,30,30),1,cv2.LINE_AA)
            cv2.putText(image,'D435 nominal view',(920,26),cv2.FONT_HERSHEY_SIMPLEX,.58,(30,30,30),1,cv2.LINE_AA)
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close();code=process.wait();renderer.close()
    if code:raise RuntimeError('ffmpeg encoding failed')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
