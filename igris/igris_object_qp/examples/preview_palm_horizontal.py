"""Viser comparison of recorded CPU-only palm-leveling A/B traces. No robot IO."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf

from igris_pyroki.bimanual_movel_pyroki import BimanualMoveLPyroki
from igris_pyroki.bimanual_object_runtime import rcv_hand_q_with_mcp_flexion, MCP_FLEXION_DEG
from igris_pyroki.bimanual_virtual_object import rotate_vector_wxyz
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.solver import load_pyroki_urdf


class Replay:
    def __init__(self, data, port):
        self.rows={key:[json.loads(line) for line in (data/f"{key}.jsonl").read_text().splitlines()]
                   for key in ("baseline","horizontal")}
        if len(self.rows["baseline"])!=len(self.rows["horizontal"]):
            raise ValueError("Matched A/B traces must have equal lengths")
        for rows in self.rows.values():
            if not rows or not all(row.get("control_quantity")=="virtual_palm_z_roll_about_grasp_axis" for row in rows):
                raise ValueError("Regenerate traces with current verify_palm_horizontal.py")
        self.adapter=BimanualMoveLPyroki(hand_q=rcv_hand_q_with_mcp_flexion(MCP_FLEXION_DEG))
        self.configurations={key:np.stack([self.adapter.to_pyroki(row["q"]) for row in rows])
                             for key,rows in self.rows.items()}
        self.server=viser.ViserServer(host="127.0.0.1",port=port)
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid("/ground",width=4.,height=4.)
        self.server.gui.add_markdown(
            "## Virtual palm +Z horizontal · Offline A/B\n"
            "**Blue: existing QP · Green: virtual +Z roll task**\n\n"
            "Recorded CPU test · fixed TOW3 input · synthetic gravity · no robot IO.\n\n"
            "Yellow: virtual palm **+Z** (perpendicular to box Z). Magenta/cyan: physical L/R **+Z**. Orange: grasp/roll axis **n**. "
            "Blue: box **+Z**. Gray: gravity **g**. Grids: horizontal. "
            "Virtual +Z is leveled; physical hand-to-box attachment angles stay fixed.")
        count=len(self.rows["baseline"])
        self.frame=self.server.gui.add_slider("Frame",0,count-1,1,count-1)
        self.play=self.server.gui.add_checkbox("Play",False)
        self.speed=self.server.gui.add_slider("Playback speed",0.1,2.,0.1,0.5)
        self.loop=self.server.gui.add_checkbox("Loop",True)
        start=self.server.gui.add_button("Start / replay")
        final=self.server.gui.add_button("Final pose")
        camera=self.server.gui.add_button("Front view")
        self.show_axes=self.server.gui.add_checkbox("Show +Z / roll / gravity",True)
        self.show_boxes=self.server.gui.add_checkbox("Show virtual boxes",True)
        self.time_text=self.server.gui.add_text("Replay time","",disabled=True)
        self.metrics={key:self.server.gui.add_markdown("") for key in self.rows}
        self.items={}
        urdf=load_pyroki_urdf(load_meshes=True)
        for key,y,color,label in (("baseline",-.6,(70,135,240,.82),"BASELINE"),
                                  ("horizontal",.6,(50,205,130,.90),"VIRTUAL PALM +Z LEVEL")):
            gravity=np.asarray(self.rows[key][0]["gravity_qp"])
            R,_=Rotation.align_vectors([[0,0,-1]],[gravity])
            offset=np.array([0.,y,.92])
            prefix=f"/{key}"
            self.server.scene.add_frame(prefix,wxyz=np.roll(R.as_quat(),1),position=offset,show_axes=False)
            robot=viser_urdf_with_rgba(ViserUrdf,self.server,urdf,root_node_name=prefix+"/robot",rgba=color)
            box=self.server.scene.add_box(prefix+"/box",dimensions=(.2,.2,.15),color=(235,170,55),opacity=.30)
            arrows=self.server.scene.add_arrows(prefix+"/directions",points=np.zeros((6,2,3),np.float32),
                colors=np.array([[245,195,20],[235,65,175],[30,205,240],[75,80,95],[240,115,25],[45,80,255]],np.uint8),
                shaft_radius=.004,head_radius=.012,head_length=.025)
            axis_labels=[self.server.scene.add_label(prefix+"/axis_label_"+str(i),text)
                         for i,text in enumerate(("Virtual palm +Z","Physical left +Z","Physical right +Z","Gravity","Grasp axis","Box +Z"))]
            level=self.server.scene.add_grid(f"/{key}_horizontal_plane",width=.65,height=.65,cell_size=.05,
                                            section_size=.25,position=(0,y,1.))
            self.server.scene.add_label(f"/{key}_label",label,position=(0,y,1.65))
            self.items[key]=(robot,box,arrows,level,R,offset,axis_labels)

        @start.on_click
        def _start(_):
            self.frame.value=0
            self.play.value=True

        @final.on_click
        def _final(_):
            self.play.value=False
            self.frame.value=count-1

        def focus(client):
            distance=max(1.65,1.8/max(client.camera.aspect,.3))
            lateral=.35 if client.camera.aspect>=1.2 else 0.
            client.camera.position=(distance,lateral,1.3)
            client.camera.look_at=(0.,lateral,.85)
            client.camera.up_direction=(0.,0.,1.)
        self.server.on_client_connect(focus)

        @camera.on_click
        def _camera(_):
            for client in self.server.get_clients().values():
                focus(client)

        self.draw(count-1)

    def draw(self,index):
        with self.server.atomic():
            for key,rows in self.rows.items():
                row=rows[index]
                robot,box,arrows,level,R,offset,axis_labels=self.items[key]
                robot.update_cfg(self.configurations[key][index])
                pose=np.asarray(row["object_pose"])
                box.position=pose[4:];box.wxyz=pose[:4]
                box.dimensions=(.20,row["width_m"],.15)
                box.visible=self.show_boxes.value
                center=pose[4:]
                normal=rotate_vector_wxyz(pose[:4],[0,1,0])
                segments=[[center,center+.25*np.asarray(row["common_finger_axis_qp"])]]
                for palm in np.asarray(row["physical_palm_poses"]):
                    segments.append([palm[4:],palm[4:]+.22*rotate_vector_wxyz(palm[:4],[0,0,1])])
                gravity_start=center+np.array([0,0,.35])
                segments.append([gravity_start,gravity_start+.25*np.asarray(row["gravity_qp"])])
                segments.append([center-.18*normal,center+.18*normal])
                box_z=rotate_vector_wxyz(pose[:4],[0,0,1])
                segments.append([center,center+.28*box_z])
                arrows.points=np.asarray(segments,np.float32)
                arrows.visible=self.show_axes.value
                for label,segment in zip(axis_labels,segments,strict=True):
                    label.position=segment[1]
                    label.visible=self.show_axes.value
                box_palm_angles=[float(np.degrees(np.arccos(np.clip(
                    box_z@rotate_vector_wxyz(palm[:4],[0,0,1]),-1,1))))
                    for palm in np.asarray(row["physical_palm_poses"])]
                level.position=R.apply(center)+offset
                left,right=row["palm_z_error_deg_left_right"]
                self.metrics[key].content=(f"### {'Blue · existing QP' if key=='baseline' else 'Green · palm +Z roll'}\n"
                    f"Virtual +Z tilt: **{abs(row['finger_error_deg']):.2f}°**  \n"
                    f"Virtual +Z vs box +Z: {np.degrees(np.arccos(np.clip(row['virtual_z_box_z_dot'],-1,1))):.2f}°  \n"
                    f"Palm +Z L / R tilt: **{abs(left):.2f}° / {abs(right):.2f}°**  \n"
                    f"Box +Z vs palm +Z L / R: {box_palm_angles[0]:.2f}° / {box_palm_angles[1]:.2f}°  \n"
                    f"L/R +Z separation: {row['palm_z_alignment_error_deg']:.2f}° (fixed grasp)  \n"
                    f"Relative pose error: {1000*row['relative_position_error_m']:.3f} mm / "
                    f"{row['relative_rotation_error_deg']:.3f}°  \n"
                    f"{'Accepted' if row['accepted'] else 'REJECTED'} · {row['reason']}")
            self.time_text.value=f"{index*self.rows['baseline'][0]['dt_s']:.2f} s / frame {index}"

    def run(self):
        print(f"PALM HORIZONTAL REPLAY http://127.0.0.1:{self.server.get_port()}/ | OFFLINE / NO ROBOT IO",flush=True)
        last_key=None
        last=time.monotonic()
        progress=0.
        try:
            while True:
                now=time.monotonic()
                elapsed=min(now-last,.1);last=now
                if self.play.value:
                    progress+=elapsed*self.speed.value/self.rows['baseline'][0]['dt_s']
                    step=int(progress)
                    if step:
                        progress-=step
                        index=self.frame.value+step
                        if index>=len(self.rows['baseline']):
                            if self.loop.value:index=0
                            else:index=len(self.rows['baseline'])-1;self.play.value=False
                        self.frame.value=index
                else:progress=0.
                key=(self.frame.value,self.show_axes.value,self.show_boxes.value)
                if key!=last_key:
                    self.draw(key[0]);last_key=key
                time.sleep(.01)
        finally:
            self.server.stop()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--port",type=int,default=8119)
    args=parser.parse_args()
    Replay(args.data,args.port).run()
