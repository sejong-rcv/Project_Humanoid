"""Render and score recorded vendor physics, including the actual floating base and box."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import argparse,json,subprocess,struct
import numpy as np
import mujoco
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from evaluate import stage,smooth
ROOT=Path(__file__).resolve().parents[3]
def model_for(out):
 import xml.etree.ElementTree as ET
 r=ET.fromstring((out/'scene.xml').read_text())
 # Rendering host 3.12 compatibility; physics was vendor MuJoCo 3.2.7.
 for a in r.findall('./actuator/position'):
  if 'dampratio' in a.attrib and a.get('kv')=='0':a.attrib.pop('kv')
 for el in r.iter():
  for k,v in list(el.attrib.items()):
   if v.startswith('/igris/'):el.set(k,str(ROOT/'igris')+v[len('/igris'):])
   elif v.startswith('/robros/configs/'):el.set(k,str(ROOT/'igris/configs')+v[len('/robros/configs'):])
 vis=r.find('visual')
 if vis is None:vis=ET.SubElement(r,'visual')
 gl=vis.find('global')
 if gl is None:gl=ET.SubElement(vis,'global')
 gl.set('offwidth','1280');gl.set('offheight','720')
 m=mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'))
 m.vis.headlight.ambient[:]=.2;m.vis.headlight.diffuse[:]=.3
 return m

def process(out,metrics_only=False):
 meta=json.loads((out/'metadata.json').read_text());inputs=json.loads((out/'input.json').read_text());input_t=np.array([f['t'] for f in inputs]);base_rot=Rotation.from_quat(meta['base_quat_xyzw']);base_pos=np.array(meta['base_position']);raw=(out/'physics.bin').read_bytes();nq,nv=struct.unpack('ii',raw[:8]);width=2+nq+nv+7
 rows=np.frombuffer(raw[8:],np.float64).reshape(-1,width);t=rows[:,0]-meta['start_wall'];keep=(t>=0)&(t<=meta['duration']);rows=rows[keep];t=t[keep]
 if len(t)<30:raise RuntimeError('insufficient actual physics recording')
 m=model_for(out);assert m.nq==nq and m.nv==nv;d=mujoco.MjData(m)
 bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'eval_box');base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis');torso=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'torso')
 hands=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name) for name in meta.get('tools',['l_wrist_connector','r_wrist_connector'])]
 elbows=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,s+'_elbow_bracket') for s in ('l','r')]
 from igris_ik.constants import URDF_JOINT_NAMES
 armj=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name) for name in URDF_JOINT_NAMES[15:29]]
 records=[]
 for row in rows:
  d.qpos[:]=row[2:2+nq];d.qvel[:]=row[2+nq:2+nq+nv];mujoco.mj_forward(m,d)
  R=Rotation.from_quat(d.xquat[torso][[1,2,3,0]]);Rb=Rotation.from_quat(d.xquat[base][[1,2,3,0]])
  records.append(np.r_[d.xpos[bid],d.xpos[base],R.as_euler('xyz')[2],(Rb.inv()*R).as_euler('xyz')[2],d.xpos[hands].ravel(),d.qvel[m.jnt_dofadr[armj]]])
 state=np.array(records);forces=rows[:,-7:];carry=(t>=27)&(t<39);squeeze=(t>=19)&(t<27)
 phases=np.array([inputs[min(np.searchsorted(input_t,sec),len(inputs)-1)]['stage'] for sec in t])
 phase_driven=meta.get('contact_driven') or meta.get('squeeze_hold')
 if phase_driven:
  carry=phases=='carry_left';squeeze=np.isin(phases,['squeeze','probe_lift','lift'])
 released=phases=='done' if phase_driven else t>=47
 threshold=min(.5,.1*meta['mass']*9.81)
 bilateral=(forces[:,0]>threshold)&(forces[:,1]>threshold);unsupported=forces[:,6]<threshold;lift=state[:,2]>meta['box_z']+.025
 stable=bilateral&unsupported&lift
 def frac(a,mask):return float(np.mean(a[mask])) if np.any(mask) else None
 desired=np.rad2deg(np.interp(t,input_t,[f['yaw'] for f in inputs]))
 torso_relative=np.rad2deg(np.unwrap(state[:,7]));torso_relative-=torso_relative[0]
 torso_world=np.rad2deg(np.unwrap(state[:,6]))
 if not meta.get('world_registered',False):torso_world-=torso_world[0]
 error=(torso_relative-desired+180)%360-180
 armv=state[:,14:28];a=np.gradient(armv,rows[:,1],axis=0);jerk=np.gradient(a,rows[:,1],axis=0)
 carry_complete=not phase_driven or bool(np.any(np.isin(phases,['lower','open','done'])))
 success=bool(carry_complete and np.any(carry) and frac(stable,carry)>=.95 and float(state[carry,2].min())>meta['box_z']+.025)
 metrics=dict(waist_strategy="separated" if meta.get("separate_waist") else "coupled",mode=meta['mode'],mass_kg=meta['mass'],actual_frames=len(t),recorded_duration_s=float(t[-1]-t[0]),pickup_achieved=bool(np.any(stable[squeeze|carry])),stable_carry=bool(success),bilateral_contact_fraction=frac(bilateral,carry),unsupported_lift_fraction=frac(unsupported&lift,carry),stable_carry_fraction=frac(stable,carry),box_min_z_carry_m=float(state[carry,2].min()) if np.any(carry) else None,box_max_z_m=float(state[:,2].max()),min_base_z_m=float(state[:,5].min()),fallen=bool(np.any(state[:,5]<.5)),torso_relative_yaw_rmse_deg=float(np.sqrt(np.mean(error[t>=5]**2))),torso_relative_yaw_span_deg=float(np.ptp(torso_relative)),physical_self_contact_fraction=float(np.mean(forces[:,3]>0)),max_self_penetration_m=float(-forces[:,4].min()),arm_velocity_p95_rad_s=float(np.percentile(np.abs(armv),95)),arm_jerk_p95_rad_s3=float(np.percentile(np.abs(jerk),95)),left_force_max_N=float(forces[:,0].max()),right_force_max_N=float(forces[:,1].max()),box_final_position_m=state[-1,:3].tolist())
 base_matrices=Rotation.from_quat(rows[:,5:9][:,[1,2,3,0]]).as_matrix()
 base_tilt=np.rad2deg(np.arccos(np.clip(base_matrices[:,2,2],-1,1)))
 metrics.update(physics_realtime_ratio=float((rows[-1,1]-rows[0,1])/(t[-1]-t[0])),initial_box_support_force_mean_N=float(forces[t<2,6].mean()),base_tilt_max_deg=float(base_tilt.max()),balance_lost=bool(np.any(base_tilt>30) or metrics['fallen']),initial_robot_support_force_max_N=float(forces[t<2,5].max()),robot_support_force_max_N=float(forces[:,5].max()),robot_support_contact_fraction=float(np.mean(forces[:,5]>.5)),physics_elapsed_s=float(rows[-1,1]-rows[0,1]),max_record_gap_s=float(np.diff(t).max()),torso_world_yaw_span_deg=float(np.ptp(torso_world)), torso_world_yaw_rmse_deg=float(np.sqrt(np.mean(((torso_world[t>=5]-desired[t>=5]+180)%360-180)**2))), base_xy_max_displacement_m=float(np.linalg.norm(state[:,3:5]-state[0,3:5],axis=1).max()), arm_moving_fraction=float(np.mean(np.max(np.abs(armv),axis=1)>.02)), released_contact_free=bool(np.any(released) and np.all(forces[released,:2]<threshold)))
 release_xy=np.array([meta['box_radius']/2**.5]*2)
 metrics['released_on_target']=bool(metrics['pickup_achieved'] and metrics['stable_carry'] and metrics['released_contact_free'] and np.linalg.norm(state[-1,:2]-release_xy)<.04 and abs(state[-1,2]-meta['box_z'])<.015)
 metrics['task_success']=bool(meta.get('motion','box')=='box' and metrics['released_on_target'] and not metrics['balance_lost'] and metrics['physical_self_contact_fraction']==0 and metrics['robot_support_contact_fraction']==0)
 patch_file=out/'physics.bin.contacts';patch_forces=None;pad_forces=None
 if patch_file.exists():
  patch_rows=np.fromfile(patch_file,np.float64).reshape(-1,7)
  patch_forces=patch_rows[np.clip(np.searchsorted(patch_rows[:,0],rows[:,0]),0,len(patch_rows)-1),1:]
  simultaneous=np.all(patch_forces[:,[0,1,3,4]]>min(.2,threshold),axis=1)
  metrics['palm_and_tip_contact_fraction_carry']=frac(simultaneous,carry)
  required_palm_force=1.5*meta['mass']*9.81/(2*meta['friction'])
  metrics['palm_support_fraction_carry']=frac(np.all(patch_forces[:,[0,3]]>=required_palm_force,axis=1),carry)
  metrics['palm_tip_force_max_N']=patch_forces[:,[0,1,3,4]].max(axis=0).tolist()
  metrics['other_hand_contact_force_max_N']=patch_forces[:,[2,5]].max(axis=0).tolist()
  contact_fraction=metrics['palm_support_fraction_carry'] if meta.get('contact_target')=='palm_priority' else metrics['palm_and_tip_contact_fraction_carry']
  if meta.get('contact_target')=='palm_seated':
   contact_fraction=None
   if (out/'physics.bin.pads').exists():
    pad_rows=np.fromfile(out/'physics.bin.pads',np.float64).reshape(-1,3)
    pad_forces=pad_rows[np.clip(np.searchsorted(pad_rows[:,0],rows[:,0]),0,len(pad_rows)-1),1:]
    palms=patch_forces[:,[0,3]]
    surface_threshold=meta.get('surface_force_N') or threshold
    supported=np.all(palms>=surface_threshold,axis=1)&np.all(pad_forces>=surface_threshold,axis=1)&np.all(palms+pad_forces>=required_palm_force,axis=1)
    contact_fraction=frac(supported,carry)
    metrics['palm_pad_contact_fraction_carry']=contact_fraction
    metrics['broad_pad_force_max_N']=pad_forces.max(0).tolist()
  metrics['task_success']=metrics['task_success'] and contact_fraction is not None and contact_fraction>=.95
 elif meta.get('contact_target') in ('palm_priority','palm_seated'):
  metrics['task_success']=False  # Palm-priority success requires recorded palm forces.
 torso_display=torso_world if meta.get('world_registered',False) else torso_relative
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2));np.savez_compressed(out/'physics.npz',t=t,qpos=rows[:,2:2+nq],qvel=rows[:,2+nq:2+nq+nv],forces=forces,state=state)
 if metrics_only:
  print(json.dumps(metrics),flush=True);return
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
 renderer=mujoco.Renderer(m,720,1280);cam=mujoco.MjvCamera();cam.lookat[:]=[0,0,.85];cam.distance=2.4;cam.azimuth=140;cam.elevation=-15
 dst=out/'teleoperation.mp4';ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','24','-i','-','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p',str(dst)],stdin=subprocess.PIPE)
 for sec in np.arange(0,min(meta['duration'],t[-1]),1/24):
  i=min(np.searchsorted(t,sec),len(t)-1);d.qpos[:]=rows[i,2:2+nq];mujoco.mj_forward(m,d);renderer.update_scene(d,camera=cam)
  frame=inputs[min(np.searchsorted(input_t,sec),len(inputs)-1)];source=frame['payload']
  for side,color in [('left',[0.,1.,1.,1.]),('right',[1.,0.,1.,1.])]:
   point=np.array(frame['world_hand_goals'][side]) if 'world_hand_goals' in frame else base_pos+base_rot.apply(source[side]['pos'])
   mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.012]*3),point,np.eye(3).ravel(),np.array(color,dtype=np.float32));renderer.scene.ngeom+=1
  im=Image.fromarray(renderer.render());dr=ImageDraw.Draw(im);dr.rectangle((0,0,1280,132 if patch_forces is not None else 104),fill=(20,25,30))
  dr.text((18,8),f"IGRIS | {'ARMS14 + WAIST' if meta.get('separate_waist') else 'UPPER17 IK'} | {meta['mode'].upper()} | {meta['mass']:g} kg | mu {meta['friction']:g} | wrist Kp {meta.get('wrist_kp',30):g} | VENDOR PHYSICS",font=font,fill='white')
  dr.text((18,38),f"{sec:05.1f}s  input: {frame['stage']} | torso desired {desired[i]:+.0f} / actual {torso_display[i]:+.1f} deg",font=font,fill='white')
  dr.text((18,68),f"L/R box force {forces[i,0]:.1f}/{forces[i,1]:.1f} N | other contact {forces[i,2]:.1f} N | base z {state[i,5]:.2f}m",font=font,fill='white')
  if patch_forces is not None:
   lp,lt,lo,rp,rt,ro=patch_forces[i]
   label='tip'
   if pad_forces is not None:lt,rt=pad_forces[i];label='broad pad'
   dr.text((18,98),f"Palm / {label}: LEFT {lp:.1f} / {lt:.1f} N | RIGHT {rp:.1f} / {rt:.1f} N",font=font,fill='white')
  dr.rectangle((0,680,1280,720),fill=(20,25,30));dr.text((18,685),f"Measured physics | cyan/magenta: task EE goals | free base | waist: {'hold' if meta['hold_waist'] else 'prescribed HMD yaw' if meta.get('separate_waist') else 'HMD yaw IK'}",font=font,fill='white')
  ff.stdin.write(im.tobytes())
 ff.stdin.close();assert ff.wait()==0;renderer.close()
 print(json.dumps(metrics),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--metrics-only',action='store_true');a=p.parse_args();process(a.out.resolve(),a.metrics_only)
