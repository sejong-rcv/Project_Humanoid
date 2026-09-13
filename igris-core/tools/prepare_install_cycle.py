"""Create loaded/unloaded scenes and check the loaded installation/capture route."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from igris_capture_control.dds import URDF_NAMES


def main():
    out=ROOT/'artifacts/install_cycle';out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'artifacts/capture_sim_default/scene_manifest.json'
    base=json.loads(source.read_text())
    tree=ET.parse(base['scene']);loaded=out/'loaded.xml';tree.write(loaded)
    for parent in tree.getroot().iter():
        for child in list(parent):
            if child.tag=='body' and child.get('name') in ('calibration_board','printed_integrated_mount','printed_printed_backing'):
                parent.remove(child)
    unloaded=out/'unloaded.xml';tree.write(unloaded)
    original=Path('/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view/artifacts/d435_collection/collection.json')
    poses=json.loads(original.read_text())['poses']
    home=np.array(base['home_q'])  # Existing simulator default; vendor HOME unknown.
    def pose(name):
        p=next(p for p in poses if p['id']==name);q=home.copy()
        for n,v in p['joints_rad'].items():q[URDF_NAMES.index(n)]=v
        return q
    install=pose('candidate_06')
    captures=[dict(id=n,q=pose(n).tolist()) for n in ('candidate_21','candidate_11')]
    route=[install]+[np.array(p['q']) for p in captures]+[install]
    model=mujoco.MjModel.from_xml_path(str(loaded));data=mujoco.MjData(model)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    adr=[model.joint(n).qposadr[0] for n in URDF_NAMES]
    wrist=model.body('r_wrist_connector').id;attached=set()
    for b in range(model.nbody):
        p=b
        while p:
            if p==wrist:attached.add(b);break
            p=int(model.body_parentid[p])
    targets=[g for g in range(model.ngeom) if model.geom_bodyid[g] not in attached]
    cad=[model.geom(n).id for n in ('integrated_mount','printed_backing')]
    clearance=[]
    for a,b in zip(route,route[1:]):
        gap=.2
        for u in np.linspace(0,1,61):
            data.qpos[adr]=(1-u)*a+u*b;mujoco.mj_forward(model,data)
            gap=min(gap,min(mujoco.mj_geomDistance(model,data,x,y,.2,None) for x in cad for y in targets))
        clearance.append(float(gap))
    if min(clearance)<.005:raise RuntimeError(f'Loaded CAD route blocked: {clearance}')
    plan=dict(base,scene=str(unloaded),loaded_scene=str(loaded),unloaded_scene=str(unloaded),
              home_q=home.tolist(),home_source=base['home_source']+' (SIM reference; vendor HOME unknown)',
              installation_q=install.tolist(),installation_source='candidate_06 used as provisional installation pose',
              captures=captures,route_clearance_m=clearance,
              mounted_cad_ids=cad,obstacle_geom_ids=targets,
              attachment_semantics='Entire bracket/backing/paper assembly attached and removed at rest; human manipulation omitted')
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(plan=str(out/'plan.json'),route_clearance_m=clearance),indent=2))


if __name__=='__main__':main()
