// Read-only observer of the vendor MuJoCo physics. No state or control writes.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <cstring>
#include <string>
static double wall() { timespec t; clock_gettime(CLOCK_REALTIME,&t); return t.tv_sec+t.tv_nsec*1e-9; }
extern "C" void mj_step(const mjModel* m,mjData* d) {
 static auto step=(void(*)(const mjModel*,mjData*))dlsym(RTLD_NEXT,"mj_step");
 step(m,d);
 const char* trigger=getenv("IGRIS_EVAL_TRIGGER");
 if(!trigger || access(trigger,F_OK)) return;
 static FILE* f=nullptr; static FILE* patches=nullptr; static FILE* pads=nullptr; static FILE* offsets=nullptr; static double last=0;
 double now=wall(); if(now-last<1./30.)return; last=now;
 if(!f) { const char* path=getenv("IGRIS_EVAL_LOG"); if(!path)return; f=fopen(path,"wb"); if(!f)return; int h[]={m->nq,m->nv}; fwrite(h,sizeof(int),2,f); patches=fopen((std::string(path)+".contacts").c_str(),"wb"); pads=fopen((std::string(path)+".pads").c_str(),"wb"); offsets=fopen((std::string(path)+".offsets").c_str(),"wb"); }
 static int box=mj_name2id(m,mjOBJ_GEOM,"eval_box_geom");
 static int left=mj_name2id(m,mjOBJ_BODY,"l_hand_rcv"),right=mj_name2id(m,mjOBJ_BODY,"r_hand_rcv");
 static int ta=mj_name2id(m,mjOBJ_GEOM,"eval_table_-1"),tb=mj_name2id(m,mjOBJ_GEOM,"eval_table_1");
 static const char* offset_names[31]={"waist_yaw_backlash","waist_roll_backlash","waist_pitch_backlash","l_hip_pitch_backlash","l_hip_roll_backlash","l_hip_yaw_backlash","l_knee_pitch_backlash","l_ankle_pitch_backlash","l_ankle_roll_backlash","r_hip_pitch_backlash","r_hip_roll_backlash","r_hip_yaw_backlash","r_knee_pitch_backlash","r_ankle_pitch_backlash","r_ankle_roll_backlash","l_shoulder_pitch_backlash","l_shoulder_roll_backlash","l_shoulder_yaw_backlash","l_elbow_pitch_backlash","l_wrist_yaw_backlash","l_wrist_roll_backlash","l_wrist_pitch_backlash","r_shoulder_pitch_backlash","r_shoulder_roll_backlash","r_shoulder_yaw_backlash","r_elbow_pitch_backlash","r_wrist_yaw_backlash","r_wrist_roll_backlash","r_wrist_pitch_backlash","neck_yaw_backlash","neck_pitch_backlash"};
 double offset_row[32]={now};
 for(int j=0;j<31;j++){int id=mj_name2id(m,mjOBJ_JOINT,offset_names[j]);if(id>=0)offset_row[j+1]=d->qpos[m->jnt_qposadr[id]];}
 if(offsets){fwrite(offset_row,sizeof(double),32,offsets);fflush(offsets);}
 double lf=0,rf=0,other=0,self=0,depth=0,table_robot=0,box_environment=0;
 double patch_forces[7]={now,0,0,0,0,0,0}; // time, left palm/tip/other, right palm/tip/other
 double pad_forces[3]={now,0,0}; // time, left/right MCP proximal plate (not distal fingertip)
 for(int i=0;i<d->ncon;i++) {
  const auto& c=d->contact[i]; int a=c.geom[0],b=c.geom[1]; if(a<0||b<0)continue;
  mjtNum force[6]; mj_contactForce(m,d,i,force);
  if(a==box || b==box) { int body=m->geom_bodyid[a==box?b:a]; if(body==left)lf+=force[0];else if(body==right)rf+=force[0];else { other+=force[0]; if(m->geom_bodyid[a==box?b:a]==0)box_environment+=force[0]; } }
  if(a==box || b==box) {
   int geom=a==box?b:a,body=m->geom_bodyid[geom];
   if(body==left || body==right) {
    const char* mesh=m->geom_type[geom]==mjGEOM_MESH ? mj_id2name(m,mjOBJ_MESH,m->geom_dataid[geom]):nullptr;
    int part=mesh && strstr(mesh,"___1_5") ? 0 : mesh && strstr(mesh,"___1_4") ? 1 : 2;
    patch_forces[1+(body==left?0:3)+part]+=force[0];
    if(mesh && strstr(mesh,"___1_6"))pad_forces[body==left?1:2]+=force[0];
   }
  }
  else if((a==ta || a==tb || b==ta || b==tb) && m->geom_bodyid[a==ta || a==tb ? b:a]>0) table_robot+=force[0];
  else if(m->geom_bodyid[a]>0 && m->geom_bodyid[b]>0 && force[0]>.1) { self++;depth=std::min(depth,(double)c.dist); }
 }
 std::vector<double> row={now,d->time};row.insert(row.end(),d->qpos,d->qpos+m->nq);row.insert(row.end(),d->qvel,d->qvel+m->nv);
 row.insert(row.end(),{lf,rf,other,self,depth,table_robot,box_environment});fwrite(row.data(),sizeof(double),row.size(),f);fflush(f);
 if(patches) { fwrite(patch_forces,sizeof(double),7,patches);fflush(patches); }
 if(pads) { fwrite(pad_forces,sizeof(double),3,pads);fflush(pads); }
}
