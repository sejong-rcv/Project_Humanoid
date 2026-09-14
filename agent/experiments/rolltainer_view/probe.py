"""Reproducible static visibility probe; no dynamics or robot command interface.

Uses drawing-prior RGB camera and actual arm kinematics, with explicitly
assumed clamp pads replacing the unrelated RCV hand visual geometry.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SOURCE = Path('/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view/configs/d435_sim.json')
W, H = 640, 360


def vec(a):
    return ' '.join(map(str, a))


def scene(cfg):
    tree = ET.parse(cfg['source_mjcf'])
    root = tree.getroot()
    world = root.find('worldbody')
    for g in root.iter('geom'):
        rgba = g.get('rgba', '.4 .4 .4 1').split()
        rgba[-1] = '1'
        g.set('rgba', ' '.join(rgba))
        g.set('group', '0')
    # Hide RCV hands: the user has friction clamps of unspecified geometry.
    for b in root.iter('body'):
        if b.get('name', '').endswith('_hand_root'):
            for g in b.iter('geom'):
                g.set('group', '5')
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth=str(W), offheight=str(H))
    ET.SubElement(visual, 'headlight', ambient='.5 .5 .5', diffuse='.6 .6 .6')
    optical = R.from_euler('y', cfg['mount_pitch_deg'], degrees=True).as_matrix() @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])
    quat = R.from_matrix(optical @ np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
    head = next(b for b in root.iter('body') if b.get('name') == 'head')
    ET.SubElement(head, 'camera', name='ego', pos=vec(cfg['head_camera_xyz_m']), quat=vec(quat), fovy=str(cfg['rgb_vertical_fov_deg']))
    for side in ['l', 'r']:
        wrist = next(b for b in root.iter('body') if b.get('name') == side+'_wrist_connector')
        ET.SubElement(wrist, 'geom', name=side+'_proxy_pad', type='box', pos='0 0 -.10', size='.045 .012 .04', rgba='.12 .55 .8 1', group='1', contype='0', conaffinity='0')
    cart = ET.SubElement(world, 'body', name='cart', pos='.3 0 0', mocap='true')
    ET.SubElement(cart, 'geom', name='support', type='box', pos='.55 0 .43', size='.55 .4 .43', rgba='.60 .43 .26 1', group='2')
    for x in [0, 1.1]:
        for y in [-.4, .4]:
            ET.SubElement(cart, 'geom', type='capsule', fromto=vec([x,y,0,x,y,1.7]), size='.012', rgba='.45 .5 .55 1', group='3')
    # Open front; side/back horizontal rails are illustrative, not measured.
    for z in [.3, .65, 1., 1.35, 1.7]:
        for y in [-.4,.4]:
            ET.SubElement(cart, 'geom', type='capsule', fromto=vec([0,y,z,1.1,y,z]), size='.006', rgba='.45 .5 .55 1', group='3')
        ET.SubElement(cart, 'geom', type='capsule', fromto=vec([1.1,-.4,z,1.1,.4,z]), size='.006', rgba='.45 .5 .55 1', group='3')
    box = ET.SubElement(world, 'body', name='target', pos='.45 0 .89', mocap='true')
    ET.SubElement(box, 'geom', name='target_box', type='box', size='.0755 .115 .03', rgba='.88 .25 .12 1', group='4')
    ET.indent(tree)
    tree.write(OUT/'scene.xml', encoding='utf-8', xml_declaration=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(SOURCE.read_text())
    scene(cfg)
    m = mujoco.MjModel.from_xml_path(str(OUT/'scene.xml'))
    d = mujoco.MjData(m)
    option = mujoco.MjvOption()
    option.geomgroup[:5] = 1
    option.geomgroup[5] = 0
    renderer = mujoco.Renderer(m, H, W)
    cid = m.camera('ego').id
    box_id = m.geom('target_box').id
    support_id = m.geom('support').id
    desired_rot = R.from_euler('y', -90, degrees=True).as_matrix()
    fy = H/(2*np.tan(np.deg2rad(cfg['rgb_vertical_fov_deg']/2)))
    rows, panels = [], []

    def solve(side, target):
        names = [side+'_'+n for n in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow_pitch','wrist_yaw','wrist_roll','wrist_pitch']]
        ids = [m.joint(n).id for n in names]
        adr = m.jnt_qposadr[ids]
        low, high = m.jnt_range[ids].T
        def residual(q):
            d.qpos[adr] = q
            mujoco.mj_forward(m,d)
            b = d.body(side+'_wrist_connector')
            rot = b.xmat.reshape(3,3)
            pad = b.xpos + rot @ np.array([0,0,-.1])
            return np.r_[10*(pad-target), R.from_matrix(desired_rot.T@rot).as_rotvec()]
        seed = np.clip(np.array([-.7, .2 if side=='l' else -.2, 0,-1.,0,0,0]),low+1e-5,high-1e-5)
        result = least_squares(residual, seed, bounds=(low+1e-6,high-1e-6), max_nfev=220)
        res = residual(result.x)
        return {'pad_position_error_mm': float(np.linalg.norm(res[:3])*100), 'orientation_error_deg': float(np.rad2deg(np.linalg.norm(res[3:]))), 'joints_rad':dict(zip(names,map(float,result.x)))}

    def visibility(points, expected):
        origin = d.cam_xpos[cid].copy()
        optical = d.cam_xmat[cid].reshape(3,3) @ np.diag([1,-1,-1])
        inside = visible = 0
        for p in points:
            local = optical.T@(p-origin)
            if local[2] <= 0:
                continue
            u,v = fy*local[:2]/local[2] + [W/2,H/2]
            if not (0 <= u < W and 0 <= v < H):
                continue
            inside += 1
            direction = p-origin
            direction /= np.linalg.norm(direction)
            geom = np.array([-1],dtype=np.int32)
            # Match the RGB renderer near plane. The drawing camera sits inside
            # the nominal head shell; record this limitation in the report.
            near = float(m.vis.map.znear*m.stat.extent)
            ray_origin = origin + direction*(near/np.dot(direction,optical[:,2]))
            mujoco.mj_ray(m,d,ray_origin,direction,np.array([1,1,1,1,1,0],dtype=np.uint8),True,-1,geom)
            visible += int(geom[0] == expected)
        return {'samples':len(points),'in_frame':inside,'visible':visible,'visible_fraction':visible/len(points)}

    for front in [.20,.30,.45,.60]:
        row_panels=[]
        for phase, dx, dz, retreat in [('approach',-.06,.12,0),('placed',0,0,0),('hands_clear',0,0,.10)]:
            d.qpos[:] = m.qpos0
            bx = front+.15+dx
            bz = .89+dz
            d.mocap_pos[m.body_mocapid[m.body('cart').id]] = [front,0,0]
            d.mocap_pos[m.body_mocapid[m.body('target').id]] = [bx,0,bz]
            fit = {s:solve(s,np.array([bx-retreat*.5, sign*(.115+.012+retreat),bz])) for s,sign in [('l',1),('r',-1)]}
            mujoco.mj_forward(m,d)
            name = f'front_{int(front*1000)}_{phase}'
            top = [np.array([bx+x,y,bz+.03]) for x in np.linspace(-.071,.071,15) for y in np.linspace(-.11,.11,21)]
            surround = [np.array([bx+x,y,.86]) for x in np.linspace(-.14,.22,19) for y in np.linspace(-.22,.22,23) if (abs(x)>.081 or abs(y)>.121) and front<=bx+x<=front+1.1]
            top_vis = visibility(top,box_id)
            support_vis = visibility(surround,support_id)
            origin = d.cam_xpos[cid].copy()
            direction = np.array([bx,0,bz+.03])-origin
            direction /= np.linalg.norm(direction)
            hit = np.array([-1],dtype=np.int32)
            first_distance = mujoco.mj_ray(m,d,origin,direction,np.array([1,1,1,1,1,0],dtype=np.uint8),True,-1,hit)
            raw_path = {'first_hit_distance_m':float(first_distance), 'first_hit_body':m.body(int(m.geom_bodyid[hit[0]])).name if hit[0]>=0 else None}
            renderer.update_scene(d,camera=cid,scene_option=option)
            rgb = renderer.render().copy()
            cv2.imwrite(str(OUT/(name+'_ego.png')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d,camera=cid,scene_option=option)
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            target_pixels = int(np.sum((seg[:,:,0]==box_id)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))))
            ext = mujoco.MjvCamera()
            ext.lookat[:] = [.65,0,.9]
            ext.distance=2.8; ext.azimuth=135; ext.elevation=-22
            renderer.update_scene(d,camera=ext,scene_option=option)
            external = renderer.render().copy()
            cv2.imwrite(str(OUT/(name+'_external.png')),cv2.cvtColor(external,cv2.COLOR_RGB2BGR))
            entry={'id':name,'cart_front_x_m':front,'phase':phase,'box_center_m':[bx,0,bz],'camera_world_m':d.cam_xpos[cid].tolist(),'neck_rad':[0,0],'ik':fit,'top_surface':top_vis,'support_neighborhood':support_vis,'target_pixels':target_pixels,'unclipped_central_optical_path':raw_path}
            rows.append(entry)
            panel=np.vstack([external,rgb])
            banner=np.full((62,W,3),245,dtype=np.uint8)
            cv2.putText(banner,f'front X={front:.2f}m | {phase}',(14,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),1)
            cv2.putText(banner,f'top visible {top_vis["visible_fraction"]:.0%} | box {target_pixels} px',(14,49),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),1)
            row_panels.append(np.vstack([banner,panel]))
            print(name, 'top',top_vis['visible_fraction'],'pixels',target_pixels,'IK mm',[round(fit[s]['pad_position_error_mm'],2) for s in fit],flush=True)
        row_image=np.hstack(row_panels)
        cv2.imwrite(str(OUT/f'front_{int(front*1000)}_sequence.jpg'),cv2.cvtColor(row_image,cv2.COLOR_RGB2BGR))
        panels.append(row_image)
    renderer.close()
    cv2.imwrite(str(OUT/'overview.jpg'),cv2.cvtColor(np.vstack(panels),cv2.COLOR_RGB2BGR))
    report={'authority':'NONE','kind':'STATIC_GEOMETRIC_VISIBILITY_ONLY','camera_prior':cfg,'source_sha256':hashlib.sha256(Path(cfg['source_mjcf']).read_bytes()).hexdigest(),'assumptions':{'units':'m','box_xyz':[.151,.230,.060],'cart_width_depth_height':[.8,1.1,1.7],'support_z':.86,'target_inset_from_front':.15,'clamp_pad_xyz':[.080,.024,.090],'clamp_visual':'proxy, RCV hand visuals hidden','robot_pose':'source fixed base; waist/neck zero; arm IK','cart':'open front; illustrative side/back rails; uniform solid stack','renderer_near_clip_m':float(m.vis.map.znear*m.stat.extent)},'limitations':['Static snapshots, no validated trajectory/contact/support/friction/collision/balance/torque.','Nominal RGB FOV only; no stereo depth, depth noise, condensation or reflectance simulation.','Drawing camera extrinsics are uncalibrated. Nominal head shell intersects the central box sight ray at about 14 mm; renderer near clipping hides it. Physical camera aperture/extrinsics need verification.','Visibility rays begin at the RGB near plane, so these are renderer-consistent visibility fractions, not full physical optical-path clearance.','Visibility fractions use uniformly sampled top-surface points, not detector accuracy.','Arm IK residuals must be considered; unreachable poses are not execution candidates.'],'frames':rows}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
