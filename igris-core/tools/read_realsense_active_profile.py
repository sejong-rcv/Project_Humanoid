"""Read device calibration only. Never opens, starts, stops or configures a sensor.

C declarations checked against librealsense v2.57.7 rs_sensor.h/rs_types.h.
Run on the robot with its existing camera library; JSON goes to stdout.
"""
import ctypes as c
import json

lib=c.CDLL('/robros/camera/env/lib/librealsense2.so.2.57.7')
P=c.c_void_p;I=c.c_int;E=c.POINTER(P)
class Intrinsics(c.Structure):
    _fields_=[('width',I),('height',I),('ppx',c.c_float),('ppy',c.c_float),
              ('fx',c.c_float),('fy',c.c_float),('model',I),('coeffs',c.c_float*5)]


def bind(name,ret,args):
    f=getattr(lib,name);f.restype=ret;f.argtypes=args;return f


error_message=bind('rs2_get_error_message',c.c_char_p,[P])
free_error=bind('rs2_free_error',None,[P])
specs={
 'rs2_get_api_version':(I,[]),'rs2_create_context':(P,[I]),
 'rs2_query_devices':(P,[P]),'rs2_get_device_count':(I,[P]),
 'rs2_create_device':(P,[P,I]),'rs2_get_device_info':(c.c_char_p,[P,I]),
 'rs2_query_sensors':(P,[P]),'rs2_get_sensors_count':(I,[P]),
 'rs2_create_sensor':(P,[P,I]),'rs2_get_sensor_info':(c.c_char_p,[P,I]),
 'rs2_get_stream_profiles':(P,[P]),'rs2_get_stream_profiles_count':(I,[P]),
 'rs2_get_stream_profile':(P,[P,I]),
 'rs2_get_stream_profile_data':(None,[P]+[c.POINTER(I)]*5),
 'rs2_get_video_stream_intrinsics':(None,[P,c.POINTER(Intrinsics)])}
functions={n:bind(n,r,a+[E]) for n,(r,a) in specs.items()}


def call(name,*args):
    error=P();result=functions[name](*args,c.byref(error))
    if error:
        message=error_message(error).decode();free_error(error)
        raise RuntimeError(name+': '+message)
    return result


def delete(name,p):bind(name,None,[P])(p)



import math,time
more={
 'rs2_create_pipeline':(P,[P]),'rs2_create_config':(P,[]),
 'rs2_config_enable_device':(None,[P,c.c_char_p]),
 'rs2_config_enable_stream':(None,[P,I,I,I,I,I,I]),
 'rs2_pipeline_start_with_config':(P,[P,P]),
 'rs2_pipeline_profile_get_streams':(P,[P]),
 'rs2_pipeline_wait_for_frames':(P,[P,c.c_uint]),
 'rs2_pipeline_stop':(None,[P])}
for n,(r,a) in more.items():functions[n]=bind(n,r,a+[E])
version=call('rs2_get_api_version');ctx=call('rs2_create_context',version)
pipe=call('rs2_create_pipeline',ctx);cfg=call('rs2_create_config')
started=False;rows=[]
try:
 call('rs2_config_enable_device',cfg,b'152122075081')
 call('rs2_config_enable_stream',cfg,2,-1,640,480,5,30)
 profile=call('rs2_pipeline_start_with_config',pipe,cfg);started=True
 for _ in range(10):
  frame=call('rs2_pipeline_wait_for_frames',pipe,2000)
  delete('rs2_release_frame',frame)
 profiles=call('rs2_pipeline_profile_get_streams',profile)
 try:
  for i in range(call('rs2_get_stream_profiles_count',profiles)):
   p=call('rs2_get_stream_profile',profiles,i);intr=Intrinsics()
   call('rs2_get_video_stream_intrinsics',p,c.byref(intr))
   def finite(x):return float(x) if math.isfinite(x) else None
   rows.append(dict(width=intr.width,height=intr.height,fx=finite(intr.fx),fy=finite(intr.fy),
    ppx=finite(intr.ppx),ppy=finite(intr.ppy),model=intr.model,coeffs=[finite(v) for v in intr.coeffs]))
 finally:delete('rs2_delete_stream_profiles_list',profiles);delete('rs2_delete_pipeline_profile',profile)
finally:
 if started:call('rs2_pipeline_stop',pipe)
 delete('rs2_delete_config',cfg);delete('rs2_delete_pipeline',pipe);delete('rs2_delete_context',ctx)
print(json.dumps(dict(mode='ACTIVE_RGB_PROFILE_QUERY',serial='152122075081',api_version=version,profiles=rows),indent=2,allow_nan=False))
