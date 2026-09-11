"""Read sensor metadata through librealsense C API, without opening streams."""
import ctypes as c
import json

lib=c.CDLL('/robros/camera/env/lib/librealsense2.so')
ptr=c.c_void_p
err=c.c_void_p()
ep=c.POINTER(ptr)
def bind(name,result,args):
    f=getattr(lib,name); f.restype=result; f.argtypes=args; return f
message=bind('rs2_get_error_message',c.c_char_p,[ptr])
free_error=bind('rs2_free_error',None,[ptr])
def call(name,result,args,*values):
    global err
    err=ptr()
    value=bind(name,result,args+[ep])(*values,c.byref(err))
    if err:
        text=message(err).decode(); free_error(err); raise RuntimeError(text)
    return value
version=call('rs2_get_api_version',c.c_int,[])
ctx=call('rs2_create_context',ptr,[c.c_int],version)
devices=call('rs2_query_devices',ptr,[ptr],ctx)
results=[]
try:
    for i in range(call('rs2_get_device_count',c.c_int,[ptr],devices)):
        dev=call('rs2_create_device',ptr,[ptr,c.c_int],devices,i)
        sensors=None
        try:
            name=call('rs2_get_device_info',c.c_char_p,[ptr,c.c_int],dev,0).decode()
            sensors=call('rs2_query_sensors',ptr,[ptr],dev)
            for j in range(call('rs2_get_sensors_count',c.c_int,[ptr],sensors)):
                sensor=call('rs2_create_sensor',ptr,[ptr,c.c_int],sensors,j)
                try:
                    scale=call('rs2_get_depth_scale',c.c_float,[ptr],sensor)
                    results.append({'device':name,'sensor_index':j,'depth_scale_m_per_unit':scale})
                except RuntimeError as exc:
                    results.append({'device':name,'sensor_index':j,'non_depth_or_query_error':str(exc)})
                finally:
                    bind('rs2_delete_sensor',None,[ptr])(sensor)
        finally:
            if sensors: bind('rs2_delete_sensor_list',None,[ptr])(sensors)
            bind('rs2_delete_device',None,[ptr])(dev)
finally:
    bind('rs2_delete_device_list',None,[ptr])(devices)
    bind('rs2_delete_context',None,[ptr])(ctx)
print(json.dumps({'api_version':version,'sensors':results},indent=2))
