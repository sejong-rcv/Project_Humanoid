"""Korean walkthrough video from torque-integrated state, with attachment stages."""
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,'/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view')
from igris_capture_control.dds import URDF_NAMES
from igris_ego_calib.vision import BoardDetector

LABELS={
 'STARTUP':('초기 준비 · HOME','Torque ON → High-level → HOME → Low-level'),
 'MOVE_INSTALL':('보드 없이 설치 자세로 이동','설치 자세 후보로 천천히 이동합니다.'),
 'SETTLE_INSTALL':('설치 자세 정착 확인','관절이 멈춘 뒤 장착 단계로 넘어갑니다.'),
 'INSTALL_WAIT':('자세 유지 · 보드 장착 대기','작업자가 브래킷 + 받침판 + 보드를 장착하는 단계입니다.'),
 'ATTACHED_HOLD':('보드 장착 완료 · 정착 확인','질량을 포함한 장착 모델로 전환했습니다.'),
 'MOVE_candidate_21':('촬영 자세 1로 이동','보드를 장착한 상태로 이동합니다.'),
 'CAPTURE_candidate_21':('촬영 1 · 정지 상태로 캡처','머리 카메라에서 보드를 관측합니다.'),
 'MOVE_candidate_11':('촬영 자세 2로 이동','다른 보드 방향으로 이동합니다.'),
 'CAPTURE_candidate_11':('촬영 2 · 정지 상태로 캡처','두 번째 관측 자세에서 정지합니다.'),
 'MOVE_INSTALL_RETURN':('설치 자세로 복귀','보드가 장착되어 있으므로 HOME으로 가지 않습니다.'),
 'SETTLE_RETURN':('제거 전 정착 확인','설치 자세가 안정될 때까지 기다립니다.'),
 'REMOVE_WAIT':('자세 유지 · 보드 제거 대기','작업자가 브래킷과 보드 전체를 제거하는 단계입니다.'),
 'REMOVED_HOLD':('보드 제거 완료','보드가 없는 상태를 확인한 뒤 복귀합니다.'),
 'MOVE_HOME':('보드 없이 HOME으로 복귀','설치물 제거 후에만 HOME 복귀를 허용합니다.'),
 'HOME_HOLD':('전체 과정 완료 · HOME 유지','설치 → 촬영 → 제거 → 복귀 순환을 마쳤습니다.'),
}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=ROOT/'artifacts/install_cycle')
    args=parser.parse_args()
    out=args.directory
    plan=json.loads((out/'plan.json').read_text());result=json.loads((out/'result.json').read_text())
    if not result['passed']:raise RuntimeError('Refuse to render failed motion as a completed workflow')
    trace=np.load(out/'trace.npz')['trace']
    models=[mujoco.MjModel.from_xml_path(plan[k]) for k in ('unloaded_scene','loaded_scene')]
    datas=[mujoco.MjData(m) for m in models]
    adrs=[[m.joint(n).qposadr[0] for n in URDF_NAMES] for m in models]
    # A neutral CAD display colour makes arm placement legible.
    for m in models:
        for g in range(m.ngeom):
            if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom(g).name not in ('integrated_mount','printed_backing'):
                m.geom_rgba[g]=[.42,.48,.53,1]
        m.vis.headlight.ambient[:]=[.65]*3
    renderers=[mujoco.Renderer(m,360,640) for m in models]
    camera=mujoco.MjvCamera();camera.lookat[:]=[.08,0,1.06];camera.distance=2.05
    camera.azimuth=225 if plan.get('arm')=='left' else 135;camera.elevation=-14
    options=mujoco.MjvOption();options.sitegroup[:]=0
    fonts={s:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s) for s in (16,18,20,25,28)}
    observations={}
    high=mujoco.Renderer(models[1],720,1280)
    detector=BoardDetector(plan['board_spec'],dict(model='opencv_pinhole',image_width=1280,image_height=720,K=plan['K'],distortion=[0.]*5))
    for endpoint in result['endpoints']:
        if endpoint['stage'].startswith('CAPTURE_'):
            row=trace[np.argmin(abs(trace[:,0]-endpoint['time_s']))];datas[1].qpos[adrs[1]]=row[1:32]
            mujoco.mj_forward(models[1],datas[1]);high.update_scene(datas[1],camera='d435_rgb',scene_option=options)
            rgb=high.render().copy();found=detector.detect(rgb)
            observations[endpoint['stage']]={k:found[k] for k in ('corner_count','reprojection_rms_px')}
            Image.fromarray(rgb).save(out/(endpoint['stage']+'_ego.png'))
    high.close()
    def render(row):
        attached=bool(row[125]);i=int(attached);model,data,renderer=models[i],datas[i],renderers[i]
        data.qpos[adrs[i]]=row[1:32];mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera=camera,scene_option=options);external=renderer.render().copy()
        renderer.update_scene(data,camera='d435_rgb',scene_option=options);ego=renderer.render().copy()
        stage_index=int(row[126]);name='STARTUP' if stage_index<0 else result['stages'][stage_index]['name']
        title,hint=LABELS[name]
        frame=Image.new('RGB',(1280,620),(240,244,247));draw=ImageDraw.Draw(frame)
        draw.rectangle((0,0,1280,89),fill=(20,34,49))
        draw.text((22,10),title,font=fonts[28],fill='white')
        arm_label='왼팔' if plan.get('arm')=='left' else '오른팔'
        draw.text((23,52),f'{arm_label} 설치 · 촬영 · 제거 시뮬레이션   |   {row[0]:04.1f} / {result["duration_s"]:.1f} 초',font=fonts[18],fill=(185,202,216))
        colour=(37,135,104) if attached else (82,101,122)
        draw.rounded_rectangle((1050,17,1256,63),radius=12,fill=colour)
        draw.text((1072,25),'보드 장착' if attached else '보드 없음',font=fonts[20],fill='white')
        frame.paste(Image.fromarray(external),(0,90));frame.paste(Image.fromarray(ego),(640,90))
        draw=ImageDraw.Draw(frame)
        draw.rectangle((12,100,154,132),fill=(20,34,49));draw.text((23,102),'외부 시점',font=fonts[18],fill='white')
        draw.rectangle((652,100,979,132),fill=(20,34,49));draw.text((663,102),'머리 카메라 · D435 명목 시야',font=fonts[18],fill='white')
        draw.text((24,464),hint,font=fonts[20],fill=(24,47,64))
        if name in ('INSTALL_WAIT','REMOVE_WAIT'):
            draw.text((24,496),'사람의 체결·분리 작업은 생략한 개념 표현입니다. 대기 시간은 영상용입니다.',font=fonts[16],fill=(152,85,16))
        elif name in observations:
            draw.text((24,496),f'정착 후 보드 코너 {observations[name]["corner_count"]}개 검출',font=fonts[18],fill=(26,119,91))
        group=(0 if name=='STARTUP' else 1 if stage_index<=3 else 2 if stage_index<=7 else 3 if stage_index<=11 else 4)
        for j,label in enumerate(('HOME 준비','설치 자세 · 장착','촬영 자세 순회','설치 자세 · 제거','HOME 복귀')):
            x=24+j*250;fill=(32,119,145) if j==group else (213,222,228)
            draw.rounded_rectangle((x,537,x+232,577),radius=9,fill=fill)
            draw.text((x+13,544),f'{j+1}  {label}',font=fonts[18],fill='white' if j==group else (70,89,104))
        draw.text((24,591),'SIM 전용 · 실제 HOME 미확인 · 사람 작업/호이스트 흔들림 미포함 · DDS 미사용',font=fonts[16],fill=(92,107,121))
        return np.array(frame),name
    video=out/'board_install_capture_remove.mp4'
    encoder=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x620',
                              '-framerate','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    saved={};snapshots=[]
    key_stages=['MOVE_INSTALL','INSTALL_WAIT','ATTACHED_HOLD','CAPTURE_candidate_21','REMOVE_WAIT','HOME_HOLD']
    try:
        for number,t in enumerate(np.arange(0,trace[-1,0],.05)):
            row=trace[np.argmin(abs(trace[:,0]-t))];frame,name=render(row)
            encoder.stdin.write(frame.tobytes())
            saved[name]=saved.get(name,0)+1
            if name in key_stages and saved[name]==20:
                image=Image.fromarray(frame);image.save(out/(name+'.png'));snapshots.append(image)
            if number%200==0:print(f'render {t:.1f}/{trace[-1,0]:.1f}s',flush=True)
    finally:
        encoder.stdin.close();code=encoder.wait()
        for r in renderers:r.close()
    if code:raise RuntimeError('Video encoding failed')
    contact=Image.new('RGB',(1280,930),'white')
    for i,im in enumerate(snapshots[:6]):contact.paste(im.resize((640,310)),((i%2)*640,(i//2)*310))
    contact.save(out/'storyboard.jpg',quality=94)
    summary=dict(video=str(video),observations=observations,operator_animation='Conceptual attachment visibility, no human motion simulation')
    (out/'render_check.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
