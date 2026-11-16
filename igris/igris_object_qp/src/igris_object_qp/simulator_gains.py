"""Read only motion.gains from a profile, without importing its DDS endpoints."""
import hashlib
import math
import tomllib
from pathlib import Path
from igris_core import joint_index


def load_owned_gains(path, joint_names, owned):
    path=Path(path)
    data=path.read_bytes()
    configured=tomllib.loads(data.decode())['motion']['gains']
    allowed={joint_names[i] for i in owned}
    gains={};ignored=[]
    for name,pair in configured.items():
        canonical=joint_names[joint_index(name)]
        if not isinstance(pair,dict) or not pair or set(pair)-{'kp','kd'}:
            raise ValueError('invalid PD gain entry: '+name)
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or
               not math.isfinite(v) or v<=0 for v in pair.values()):
            raise ValueError('PD gains must be positive finite numbers: '+name)
        if canonical in allowed:gains[canonical]={k:float(v) for k,v in pair.items()}
        else:ignored.append(name)
    if not gains:raise ValueError('profile has no owned-joint PD gains')
    return gains,dict(source=str(path.resolve()),sha256=hashlib.sha256(data).hexdigest(),
                     overrides=gains,ignored_non_owned=sorted(ignored),
                     fallback_joints=sorted(allowed-set(gains)),
                     fallback='container kp_sim/kd_sim; no implicit manufacturer gain profile')
