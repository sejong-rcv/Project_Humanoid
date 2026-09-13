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


version=call('rs2_get_api_version');context=call('rs2_create_context',version)
devices=call('rs2_query_devices',context);rows=[]
try:
 for di in range(call('rs2_get_device_count',devices)):
    dev=call('rs2_create_device',devices,di)
    name=call('rs2_get_device_info',dev,0).decode()
    serial=call('rs2_get_device_info',dev,1).decode()
    sensors=call('rs2_query_sensors',dev)
    try:
     for si in range(call('rs2_get_sensors_count',sensors)):
        sensor=call('rs2_create_sensor',sensors,si)
        sensor_name=call('rs2_get_sensor_info',sensor,0).decode()
        try:
         if 'RGB' not in sensor_name:continue
         profiles=call('rs2_get_stream_profiles',sensor)
         try:
          seen=set()
          for pi in range(call('rs2_get_stream_profiles_count',profiles)):
            profile=call('rs2_get_stream_profile',profiles,pi)
            stream,fmt,index,uid,fps=[I() for _ in range(5)]
            call('rs2_get_stream_profile_data',profile,*[c.byref(v) for v in (stream,fmt,index,uid,fps)])
            if stream.value!=2:continue
            intr=Intrinsics();call('rs2_get_video_stream_intrinsics',profile,c.byref(intr))
            if (intr.width,intr.height)!=(640,480):continue
            item=dict(device=name,serial=serial,sensor=sensor_name,width=intr.width,height=intr.height,
                      fx=intr.fx,fy=intr.fy,ppx=intr.ppx,ppy=intr.ppy,model=intr.model,coeffs=list(intr.coeffs))
            key=json.dumps(item,sort_keys=True)
            if key not in seen:rows.append(item);seen.add(key)
         finally:delete('rs2_delete_stream_profiles_list',profiles)
        finally:delete('rs2_delete_sensor',sensor)
    finally:delete('rs2_delete_sensor_list',sensors);delete('rs2_delete_device',dev)
finally:delete('rs2_delete_device_list',devices);delete('rs2_delete_context',context)
print(json.dumps(dict(api_version=version,mode='READ_ONLY_PROFILE_QUERY',sensor_opened=False,profiles=rows),indent=2))
