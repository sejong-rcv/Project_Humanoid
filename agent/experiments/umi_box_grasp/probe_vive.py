"""Read-only SteamVR tracker probe. Does not launch SteamVR or send commands."""
import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--output', type=Path, default=Path('artifacts/vive_probe.json'))
    args = parser.parse_args()
    if not 0 < args.seconds <= 120:
        parser.error('--seconds must be in (0, 120]')
    import openvr
    result = {'runtime_initialized': False, 'trackers': {},
              'pose_origin': 'Standing', 'prediction_seconds': 0,
              'note': 'Host query timestamps are not hardware sample timestamps.'}
    initialized = False
    try:
        vr = openvr.init(openvr.VRApplication_Background)
        initialized = True
        result['runtime_initialized'] = True
        started = time.monotonic()
        polls = 0
        while time.monotonic() - started < args.seconds:
            poses = vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0,
                                                        openvr.k_unMaxTrackedDeviceCount)
            for index, pose in enumerate(poses):
                if vr.getTrackedDeviceClass(index) != openvr.TrackedDeviceClass_GenericTracker:
                    continue
                serial = vr.getStringTrackedDeviceProperty(index, openvr.Prop_SerialNumber_String)
                record = result['trackers'].setdefault(serial, {'observations': 0, 'valid': 0, 'connected': 0})
                record['observations'] += 1
                record['connected'] += int(pose.bDeviceIsConnected)
                if pose.bPoseIsValid and pose.bDeviceIsConnected:
                    record['valid'] += 1
                    record['last_matrix_3x4'] = [[float(pose.mDeviceToAbsoluteTracking[i][j]) for j in range(4)] for i in range(3)]
                    record['last_host_monotonic_s'] = time.monotonic()
                record['last_tracking_result'] = int(pose.eTrackingResult)
            polls += 1
            time.sleep(max(0., started + polls / 60 - time.monotonic()))
        result['polls'] = polls
        result['elapsed_s'] = time.monotonic() - started
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if initialized:
            openvr.shutdown()
    result['any_valid_tracker'] = any(x['valid'] > 0 for x in result['trackers'].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result['any_valid_tracker'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
