// Simulation-only observer: vendor mj_step executes unchanged before recording.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/syscall.h>

extern "C" void mj_step(const mjModel* m, mjData* d) {
  static auto step = reinterpret_cast<void(*)(const mjModel*, mjData*)>(dlsym(RTLD_NEXT, "mj_step"));
  step(m, d);
  const char* path = getenv("WBC_PHYSICS_LOG");
  if (!path) return;
  static FILE* file = nullptr;
  static unsigned long count = 0;
  static std::vector<int> bodies;
  if (++count % 7) return;
  if (!file) {
    file = fopen(path, "wb");
    if (!file) { perror(path); abort(); }
    for (const char* name : {"pelvis", "torso", "l_foot_original", "r_foot_original"}) {
      int id = mj_name2id(m, mjOBJ_BODY, name);
      if (id < 0) { fprintf(stderr, "Missing observed body: %s\n", name); abort(); }
      bodies.push_back(id);
    }
    int header[] = {m->nq, m->nv, m->nu};
    // Identify the actual physics thread; the busiest thread may be the viewer.
    FILE* tid = fopen((std::string(path) + ".tid").c_str(), "w");
    if (!tid) { perror("physics tid log"); abort(); }
    fprintf(tid, "%ld\n", syscall(SYS_gettid));
    fclose(tid);
    fwrite(header, sizeof(int), 3, file);
    mj_saveModel(m, (std::string(path) + ".mjb").c_str(), nullptr, 0);
    FILE* map = fopen((std::string(path) + ".map").c_str(), "w");
    for (int j=0; j<m->njnt; ++j)
      fprintf(map,"joint\t%s\t%d\t%d\n",mj_id2name(m,mjOBJ_JOINT,j),m->jnt_qposadr[j],m->jnt_dofadr[j]);
    for (int b=0; b<m->nbody; ++b)
      fprintf(map,"body\t%s\t%d\n",mj_id2name(m,mjOBJ_BODY,b),b);
    fprintf(map,"model\ttimestep\t%.17g\n",m->opt.timestep);
    fclose(map);
  }
  timespec now; clock_gettime(CLOCK_MONOTONIC, &now);
  std::vector<double> row = {now.tv_sec+now.tv_nsec*1e-9, d->time};
  row.insert(row.end(),d->qpos,d->qpos+m->nq);
  row.insert(row.end(),d->qvel,d->qvel+m->nv);
  row.insert(row.end(),d->ctrl,d->ctrl+m->nu);
  row.insert(row.end(),d->actuator_force,d->actuator_force+m->nu);
  for (int body : bodies) {
    row.insert(row.end(),d->xpos+3*body,d->xpos+3*body+3);
    row.insert(row.end(),d->xquat+4*body,d->xquat+4*body+4);
  }
  mjtNum velocity[6]; mj_objectVelocity(m,d,mjOBJ_BODY,bodies[1],velocity,1);
  row.insert(row.end(),velocity,velocity+6);
  double forces[2] = {0,0};
  for (int i=0;i<d->ncon;++i) {
    const auto& c=d->contact[i];
    if(c.geom[0]<0 || c.geom[1]<0) continue;
    int a=m->geom_bodyid[c.geom[0]], b=m->geom_bodyid[c.geom[1]];
    for (int foot=0;foot<2;++foot) {
      if ((a==bodies[foot+2] && b==0)||(b==bodies[foot+2] && a==0)) {
        mjtNum force[6]; mj_contactForce(m,d,i,force); forces[foot]+=force[0];
      }
    }
  }
  row.insert(row.end(),forces,forces+2);
  fwrite(row.data(),sizeof(double),row.size(),file); fflush(file);
}
