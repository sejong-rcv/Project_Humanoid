"""Sender transport defaults, applied before the first DDS participant exists."""

import fcntl
import logging
import os
from pathlib import Path
import socket
import struct

PROFILE = Path(__file__).with_name('fastdds_sender.xml')
LOG = logging.getLogger(__name__)


def configure_sender_transport(environ=None, net_root=Path('/sys/class/net')):
    env = os.environ if environ is None else environ
    rmw = env.setdefault('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp')
    if rmw != 'rmw_fastrtps_cpp':
        LOG.warning('Explicit RMW=%s; Fast DDS UDP size limit is not applied', rmw)
        return None
    explicit = [env[k] for k in ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE')
                if env.get(k)]
    if len(set(explicit)) > 1:
        raise ValueError('Conflicting FASTRTPS_DEFAULT_PROFILES_FILE and FASTDDS_DEFAULT_PROFILES_FILE')
    profile = Path(explicit[0]).expanduser().resolve() if explicit else PROFILE.resolve()
    if not profile.is_file():
        raise FileNotFoundError(f'Fast DDS profile not found: {profile}')
    if env.get('SKIP_DEFAULT_XML') == '1':
        raise ValueError('SKIP_DEFAULT_XML=1 would disable the sender transport profile')
    if profile == PROFILE.resolve():
        interface = net_root / 'enp87s0'
        if not interface.is_dir():
            raise ValueError('Sender Ethernet enp87s0 is missing; use an explicit Fast DDS profile for this host')
        mtu = int((interface / 'mtu').read_text())
        if mtu < 1428:
            raise ValueError(f'Ethernet MTU {mtu} cannot carry the configured 1400-byte UDP payload')
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                # SIOCGIFADDR: DDS must not initialize with only loopback before DHCP completes.
                address = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack('256s', b'enp87s0'))[20:24]
        except OSError as exc:
            raise ValueError('Ethernet enp87s0 has no IPv4 address yet; retry after network readiness') from exc
        if address == b'\0' * 4:
            raise ValueError('Ethernet enp87s0 has no usable IPv4 address yet')
        LOG.info('DDS Ethernet=enp87s0 UDP payload<=1400 bytes; MTU=%d; local SHM enabled', mtu)
    else:
        LOG.warning('Using explicit DDS profile; default Ethernet/1400-byte settings are not enforced')
    # Cover both environment names consistently; preserve ROS domain and joint DDS settings.
    env['FASTRTPS_DEFAULT_PROFILES_FILE'] = str(profile)
    env['FASTDDS_DEFAULT_PROFILES_FILE'] = str(profile)
    LOG.info('DDS profile=%s', profile)
    return profile
