"""Offline diagnostic only; never installs calibration or changes raw captures."""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/live_calibration_20260911'


def main():
    samples = json.loads((OUT / 'partial_capture_quality.json').read_text())['samples']
    groups = sorted({s['group'] for s in samples})
    chosen = [min((s for s in samples if s['group'] == g),
                  key=lambda s: (-s['corners'], s['planarity_fit_rms_px'])) for g in groups]
    board = cv2.aruco.CharucoBoard((5, 7), .025, .018,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    xyz = board.getChessboardCorners()
    objects, pixels = [], []
    for s in chosen:
        m = json.loads((Path(s['path']) / 'metadata.json').read_text())
        assert m['detection']['image_size'] == [640, 480]
        objects.append(xyz[np.asarray(m['detection']['corner_ids'], dtype=int)].astype(np.float32))
        pixels.append(np.asarray(m['detection']['corners_px'], np.float32))
    models = {
        'pinhole_zero_distortion': cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3,
        'radial_k1_k2': cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
        'brown_five_coefficients': 0,
    }
    results = []
    for name, flags in models.items():
        for omitted in [None, *range(len(groups))]:
            idx = [i for i in range(len(groups)) if i != omitted]
            entry = {'model': name, 'fit_groups': [groups[i] for i in idx],
                     'omitted_group': None if omitted is None else groups[omitted]}
            try:
                rms, k, d, rv, tv, sk, se, per = cv2.calibrateCameraExtended(
                    [objects[i] for i in idx], [pixels[i] for i in idx], (640, 480),
                    None, None, flags=flags,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-10))
                entry.update(fit_rms_px=float(rms), K=k.tolist(), distortion=d.ravel().tolist(),
                             intrinsic_stddev=sk.ravel().tolist(), per_view_rms_px=per.ravel().tolist())
                if omitted is not None:
                    ok, r, t = cv2.solvePnP(objects[omitted], pixels[omitted], k, d)
                    if ok:
                        pred = cv2.projectPoints(objects[omitted], r, t, k, d)[0].reshape(-1, 2)
                        entry['omitted_image_pnp_fit_rms_px'] = float(np.sqrt(np.mean(np.sum((pred-pixels[omitted])**2, axis=1))))
            except cv2.error as e:
                entry['error'] = str(e)
            results.append(entry)
    report = {'kind': 'DIAGNOSTIC_IMAGE_DERIVED_INTRINSICS_NOT_FOR_USE',
              'opencv_version': cv2.__version__, 'independent_pose_groups': len(groups),
              'selected_samples': chosen, 'runs': results, 'accepted': False,
              'limitations': ['Only four distinct observed poses; insufficient independent fit and validation groups.',
                              'Same-pose sibling frames excluded from fitting and splitting.',
                              'Omitted-image PnP refits its pose: residual is not external accuracy or hand-eye validation.',
                              'Raw capture validity and exposure synchronization remain unverified.',
                              'No calibration installed; no robot or camera commands issued.']}
    def finite(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, list):
            return [finite(v) for v in value]
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        return value
    (OUT / 'rgb_intrinsics_diagnostic.json').write_text(json.dumps(finite(report), indent=2) + '\n')
    for r in results:
        if 'K' in r:
            k = np.asarray(r['K'])
            print(r['model'], r['omitted_group'], 'rms', round(r['fit_rms_px'], 3),
                  'fx/fy/cx/cy', np.round([k[0,0],k[1,1],k[0,2],k[1,2]], 2).tolist())
        else:
            print(r['model'], r['omitted_group'], r['error'])


if __name__ == '__main__':
    main()
