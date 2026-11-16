"""Opt-in diagnostic for one pinned vendor SIM binary, never a hardware API.

Reproduces the approved 2026-09-14 isolated WalkV5 heading experiment.
Requires private PID namespace, network none, and SYS_PTRACE in that container.
"""
import hashlib
import math
import os
import struct
from pathlib import Path

BINARY_SHA256='5003375d46f80d7e1064b50a1933e0a1fb70f7566724ac682379ef909beb8b9b'

def validate_scope(manifest, interfaces, domain, digest, target):
    if (manifest.get('kind')!='vendor-sim-network-none' or
        manifest.get('heading_diagnostic') is not True or
        sorted(interfaces)!=['lo'] or domain!='223' or digest!=BINARY_SHA256 or
        not math.isfinite(target)):
        raise RuntimeError('heading diagnostic scope/binary mismatch')

class HeadingDiagnostic:
    def __init__(self, manifest, target=0.):
        # Guard environment BEFORE opening any process memory for writing.
        validate_scope(manifest,os.listdir('/sys/class/net'),os.environ.get('ROS_DOMAIN_ID'),
                       BINARY_SHA256,target)
        candidates=[]
        for proc in Path('/proc').iterdir():
            if proc.name.isdigit():
                try:
                    if (proc/'comm').read_text().strip()=='sim':candidates.append(proc)
                except FileNotFoundError:pass
        if len(candidates)!=1:raise RuntimeError('expected exactly one isolated sim')
        proc=candidates[0]
        digest=hashlib.sha256((proc/'exe').read_bytes()).hexdigest()
        validate_scope(manifest,os.listdir('/sys/class/net'),os.environ.get('ROS_DOMAIN_ID'),digest,target)
        lines=(proc/'maps').read_text().splitlines()
        base=int(next(l.split('-')[0] for l in lines
            if '/igris_c_controller/sim' in l and l.split()[2]=='00000000'),16)
        self.fd=os.open(proc/'mem',os.O_RDWR)
        self.target=target;self.digest=digest;self.pid=int(proc.name)
        try:
            regions=[]
            for line in lines:
                parts=line.split();a,b=[int(v,16) for v in parts[0].split('-')]
                if parts[1].startswith('rw') and (len(parts)==5 or parts[-1] in ('[heap]','[stack]')) and b-a<128*1024*1024:
                    regions.append((a,b,self.read(a,b-a)))
            def matches(pattern):
                hits=[]
                for a,b,data in regions:
                    i=data.find(pattern)
                    while i>=0:
                        if i%8==0:hits.append((a+i,a,b))
                        i=data.find(pattern,i+8)
                return hits
            objects=[]
            for vtable in (0xF6910,0xF69D0):
                hits=matches(struct.pack('<Q',base+vtable))
                if len(hits)!=1:raise RuntimeError('ambiguous WalkModule identity')
                objects.append(hits[0][0])
            managers=[]
            for address,a,b in matches(struct.pack('<QQ',*objects)):
                address-=0x28
                if a<=address and address+0x24b0<b:
                    data=self.read(address+0x24a0,16)
                    if struct.unpack_from('<I',data)[0]<=10 and data[8]<=2:managers.append(address)
            if len(managers)!=1:raise RuntimeError('ambiguous manager identity')
            self.manager=managers[0];self.v5=objects[1]
            mode,slot=self.active()
            if (mode,slot)!=(4,2):raise RuntimeError('WalkV5 is not active')
            # Target first, enable byte last; diagnostic only, not mutex-safe API.
            if self.read(self.v5+0x37b,1)!=b'\x00':raise RuntimeError('heading already enabled unexpectedly')
            if os.pwrite(self.fd,struct.pack('<d',target),self.v5+0x380)!=8:raise RuntimeError('target write failed')
            if os.pwrite(self.fd,b'\x01',self.v5+0x37b)!=1:raise RuntimeError('flag write failed')
            self.verify()
        except BaseException:
            self.close();raise

    def read(self,address,size):return os.pread(self.fd,size,address)
    def active(self):
        data=self.read(self.manager+0x24a0,16)
        return struct.unpack_from('<I',data)[0],data[8]
    def verify(self):
        enabled=self.read(self.v5+0x37b,1)==b'\x01'
        target=struct.unpack('<d',self.read(self.v5+0x380,8))[0]
        if not enabled or target!=self.target:raise RuntimeError('heading readback mismatch')
        mode,slot=self.active()
        return dict(enabled=enabled,target_yaw_rad=target,mode=mode,active_slot=slot,
                    pid=self.pid,binary_sha256=self.digest,method='SIM diagnostic memory write')
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
