import json

def encode(d: dict) -> bytes:
    return json.dumps(d).encode("utf-8")

def decode(b: bytes) -> dict:
    return json.loads(b.decode("utf-8"))

def result_to_dict(success, q, pos_err, rot_err, self_collision=False, world_collision=False):
    return {"success": bool(success), "q": [float(x) for x in q],
            "pos_err": float(pos_err), "rot_err": float(rot_err),
            "self_collision": bool(self_collision), "world_collision": bool(world_collision)}
