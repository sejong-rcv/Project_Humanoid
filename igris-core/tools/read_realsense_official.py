import sys,zipfile,json,math
from pathlib import Path
wheel=Path('/tmp/igris-rs-probe-20260911.whl');target=Path('/tmp/igris-rs-sdk-20260911')
with zipfile.ZipFile(wheel) as z:
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
 z.extractall(target)
sys.path.insert(0,str(target))
import pyrealsense2 as rs
ctx=rs.context();devices=list(ctx.query_devices())
rows=[]
def pack(v):
 def fin(x):return float(x) if math.isfinite(x) else None
 return dict(width=v.width,height=v.height,fx=fin(v.fx),fy=fin(v.fy),ppx=fin(v.ppx),ppy=fin(v.ppy),model=str(v.model),coeffs=[fin(x) for x in v.coeffs])
for d in devices:
 if d.get_info(rs.camera_info.serial_number)!='152122075081':continue
 for s in d.query_sensors():
  seen=set()
  for p in s.get_stream_profiles():
   if p.stream_type() not in (rs.stream.color,rs.stream.depth) or not p.is_video_stream_profile():continue
   v=p.as_video_stream_profile()
   if (v.width(),v.height())!=(640,480):continue
   r=pack(v.get_intrinsics());r['stream']=str(p.stream_type());key=json.dumps(r,sort_keys=True)
   if key in seen:continue
   seen.add(key);rows.append(r)
 name=d.get_info(rs.camera_info.name);fw=d.get_info(rs.camera_info.firmware_version)
print(json.dumps(dict(sdk='pyrealsense2 2.58.4.10922 official PyPI',device=name,firmware=fw,serial='152122075081',profiles=rows,sensor_opened=False),indent=2,allow_nan=False))
