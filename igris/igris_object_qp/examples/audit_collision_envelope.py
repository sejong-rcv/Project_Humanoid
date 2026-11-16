"""Static visual-mesh vertex coverage; no robot IO or dynamics."""
import json
from pathlib import Path
import numpy as np
import trimesh
from igris_pyroki.solver import COLLISION_SPHERES,load_pyroki_urdf
from igris_pyroki import solver

root=Path(solver.__file__).parent/'data/igris_c_description'
urdf=load_pyroki_urdf()
result={}
for name in ['torso']+[s+n for s in ('l_','r_') for n in ('shoulder_frame','shoulder_bracket','upper_arm','elbow_bracket','forearm')]:
    link=urdf.link_map[name]
    points=[]
    for v in link.visuals:
        m=v.geometry.mesh
        if m is None:continue
        path=root/m.filename.split('igris_c_description/')[-1]
        mesh=trimesh.load(path,force='mesh',process=False)
        p=np.asarray(mesh.vertices)*np.asarray(m.scale if m.scale is not None else [1,1,1])
        if v.origin is not None:p=trimesh.transform_points(p,v.origin)
        points.append(p)
    vertices=np.concatenate(points)
    spec=COLLISION_SPHERES.get(name)
    info=dict(vertices=len(vertices),bounds_m=[vertices.min(0).tolist(),vertices.max(0).tolist()],sphere_count=0 if spec is None else len(spec['radii']))
    if spec is not None:
        clearance=np.min(np.linalg.norm(vertices[:,None,:]-np.asarray(spec['centers'])[None,:,:],axis=2)-np.asarray(spec['radii']),axis=1)
        info.update(vertex_covered_fraction=float(np.mean(clearance<=0)),max_uncovered_m=float(max(0,max(clearance))))
    result[name]=info
print(json.dumps(result,indent=2))
destination=Path('outputs/collision_envelope_audit_20260918.json')
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(result,indent=2))
