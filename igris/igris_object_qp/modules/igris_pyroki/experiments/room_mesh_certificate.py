"""Offline surface-clearance certificates, not a solid containment checker.

Face partitions retain every triangle. A separating plane for the cell vertices
also separates their convex hulls. Returned gaps are recomputed from vertices,
not accepted from optimizer status. Use only after excluding solid containment.
"""
import numpy as np

ANCHORS=('l_hip_bracket','r_hip_bracket','l_wrist_connector','r_wrist_connector')


def points_in_anchor(points,geometry):
    points=np.asarray(points,dtype=float)
    low,high=points.min(0),points.max(0)
    scaled=(points-(low+high)/2)*(np.asarray(geometry['size_m'])/(high-low))
    transform=np.asarray(geometry['local_matrix'])
    return scaled@transform[:3,:3].T+transform[:3,3]


def mesh_cells(vertices, faces, depth=6):
    vertices,faces=np.asarray(vertices),np.asarray(faces)
    if not len(faces):
        raise ValueError('Empty mesh')
    if depth<=0 or len(faces)<2:
        return [vertices[np.unique(faces)]]
    centers=vertices[faces].mean(axis=1)
    axis=np.ptp(centers,axis=0).argmax()
    order=np.argsort(centers[:,axis]);mid=len(faces)//2
    return (mesh_cells(vertices,faces[order[:mid]],depth-1)
            +mesh_cells(vertices,faces[order[mid:]],depth-1))


def separation_lower_bound(a,b):
    from scipy.optimize import linprog
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=3 or b.shape[1]!=3 or
        not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Expected finite nonempty xyz vertices')
    box_gap=float(np.linalg.norm(np.maximum(np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)),0)))
    if box_gap>=.005000001:
        return box_gap-1e-9
    center=(a.mean(0)+b.mean(0))/2;a=a-center;b=b-center
    matrix=np.vstack((np.column_stack((a,-np.ones(len(a)),np.zeros(len(a)))),
                      np.column_stack((-b,np.zeros(len(b)),np.ones(len(b))))))
    result=linprog([0,0,0,1,-1],A_ub=matrix,b_ub=np.zeros(len(matrix)),
                   bounds=[(-1,1)]*3+[(None,None)]*2,method='highs')
    if not result.success or not np.isfinite(result.x).all():
        return box_gap-1e-9
    normal=result.x[:3];norm=np.linalg.norm(normal)
    if norm<1e-9:
        return box_gap-1e-9
    normal=normal/norm
    return max(box_gap,float(np.min(b@normal)-np.max(a@normal)))-1e-9


def export_snapshot_meshes(snapshot):
    """Run with Isaac's USD Python libraries; never opens a simulator or writes USD."""
    import hashlib
    import json
    from pathlib import Path
    from pxr import Usd,UsdGeom
    snapshot=Path(snapshot)
    s=json.loads(snapshot.read_text())
    if hashlib.sha256(Path(s['source']).read_bytes()).hexdigest()!=s['source_sha256']:
        raise ValueError('Source USD changed')
    stage=Usd.Stage.Open(s['source']);data={};entries=[]
    for g in s['robot_geometry']:
        if g['link'] not in ANCHORS:
            continue
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(g['path']))
        points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get())==3):
            raise ValueError('Non-triangle mesh: '+g['path'])
        index=len(entries)
        data[f'v{index}']=points_in_anchor(points,g)
        data[f'f{index}']=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        entries.append(dict(path=g['path'],link=g['link']))
    out=snapshot.parent/'hip_hand_meshes.npz';np.savez(out,**data)
    meta=dict(entries=entries,snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
              mesh_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('EXPORTED',out,len(entries),'mesh pieces',flush=True)


class HipHandCertificate:
    """Narrow refinement only for same-side hip/hand proxy pairs, offline only."""
    def __init__(self,snapshot,ik):
        import hashlib
        import json
        from pathlib import Path
        snapshot=Path(snapshot);s=json.loads(snapshot.read_text())
        out=snapshot.parent/'hip_hand_meshes.npz'
        meta=json.loads(out.with_suffix('.json').read_text())
        if (meta['snapshot_sha256']!=hashlib.sha256(snapshot.read_bytes()).hexdigest() or
            meta['mesh_sha256']!=hashlib.sha256(out.read_bytes()).hexdigest()):
            raise ValueError('Mesh certificate snapshot/hash mismatch')
        expected=[g['path'] for g in s['robot_geometry'] if g['link'] in ANCHORS]
        if [g['path'] for g in meta['entries']]!=expected:
            raise ValueError('Incomplete mesh coverage')
        self.parts={link:[] for link in ANCHORS}
        with np.load(out,allow_pickle=False) as data:
            for i,g in enumerate(meta['entries']):
                v=data[f'v{i}'];faces=data[f'f{i}']
                self.parts[g['link']].append((v,mesh_cells(v,faces)))
        self.ik=ik

    def refine(self,configuration,proxy_distances):
        """Keep every other proxy unchanged. Reject possible solid containment."""
        from scipy.spatial.transform import Rotation
        values=np.array(proxy_distances,copy=True);evidence=[]
        fk=np.asarray(self.ik.robot.forward_kinematics(self.ik.to_pyroki(configuration)))
        for side in ('l','r'):
            label={side+'_hip_bracket',side+'_hand_root'}
            indices=[i for i,pair in enumerate(self.ik.collision.pair_links) if set(pair)==label and values[i]<.005]
            if not indices:
                continue
            groups=[]
            for link in (side+'_hip_bracket',side+'_wrist_connector'):
                pose=fk[self.ik.robot.links.names.index(link)]
                rotation=Rotation.from_quat(pose[:4],scalar_first=True).as_matrix()
                groups.append([(v@rotation.T+pose[4:],[c@rotation.T+pose[4:] for c in cells])
                               for v,cells in self.parts[link]])
            gap=float('inf')
            for a,ac in groups[0]:
                for b,bc in groups[1]:
                    coarse=separation_lower_bound(a,b)
                    if coarse<=0:
                        # This check is not a solid containment oracle.
                        gap=min(gap,coarse)
                    elif coarse>=.005:
                        gap=min(gap,coarse)
                    else:
                        gap=min(gap,min(separation_lower_bound(x,y) for x in ac for y in bc))
            if not np.isfinite(gap):
                raise ValueError('Missing hip/hand geometry')
            for i in indices:
                evidence.append(dict(links=list(self.ik.collision.pair_links[i]),proxy_m=float(values[i]),certificate_m=gap))
                values[i]=gap
        return values,evidence


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Export captured local mesh geometry without running Isaac')
    parser.add_argument('snapshot')
    export_snapshot_meshes(parser.parse_args().snapshot)
