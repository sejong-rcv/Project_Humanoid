"""Build the subscriber with the same bundled DDS archives as the SDK."""
from pathlib import Path
import subprocess
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sdk', type=Path, required=True, help='IGRIS C SDK root containing cyclonedds/')
SDK=parser.parse_args().sdk.resolve()
out=ROOT/'artifacts/tow3_dds_runtime'
out.mkdir(parents=True, exist_ok=True)
compat=out/'glibc_compat_scanf.o'
subprocess.run(['gcc','-c',str(ROOT/'tools/glibc_compat_scanf.c'),'-o',str(compat)],check=True)
cmd=['g++','-O2','-std=c++17',str(ROOT/'tools/tow3_masterarm_feed.cpp'),str(compat)]
for path in ['cyclonedds/include','cyclonedds/thirdparty/include','cyclonedds/thirdparty/include/ddscxx']:cmd += ['-I'+str(SDK/path)]
for path in ['cyclonedds/lib','cyclonedds/thirdparty/lib']:cmd += ['-L'+str(SDK/path)]
cmd += ['-ligris_c_sdk_lib','-lddscxx','-lddsc','-lpthread','-ldl','-o',str(out/'tow3_masterarm_feed')]
subprocess.run(cmd,check=True)
print(out/'tow3_masterarm_feed')
