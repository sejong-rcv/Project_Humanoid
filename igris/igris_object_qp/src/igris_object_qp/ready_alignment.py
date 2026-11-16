"""Offline time-origin alignment of independently measured left/right arms."""
import bisect
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

from .ready_sequence_preview import Playback

SCHEMA = 'igris-ready-bimanual-sequence-v1'
INDICES = list(range(15, 29))


class Alignment:
    def __init__(self, left, right):
        self.players = (Playback(left), Playback(right))
        if left['side'] != 'left' or right['side'] != 'right':
            raise ValueError('Select a left sequence and a right sequence, in that order')
        # Non-arm joints are context only, not merged control targets.
        self.reference = np.array(left['reference_q31'], dtype=float)
        self.set_starts(0., 0.)

    def set_starts(self, left, right):
        starts = (float(left), float(right))
        for start, player in zip(starts, self.players):
            if not np.isfinite(start) or not 0 <= start <= player.duration:
                raise ValueError('Start must be within the source timeline')
        self.starts = starts
        self.duration = max(p.duration-s for p, s in zip(self.players, starts))

    def sample(self, cursor):
        if not np.isfinite(cursor):
            raise ValueError('Playback time must be finite')
        cursor = float(np.clip(cursor, 0., self.duration))
        q31 = self.reference.copy()
        info = []
        for p, start in zip(self.players, self.starts):
            source_time = min(p.duration, start+cursor)
            q, index, gap = p.sample(source_time)
            indices = p.data['joint_indices']
            q31[indices] = q[indices]
            info.append(dict(source_time_s=source_time, sample_index=index,
                             gap=gap, end_hold=start+cursor >= p.duration))
        return q31, info

    def export(self, sources):
        from igris_core import URDF_JOINT_NAMES
        if self.duration <= 0:
            raise ValueError('Both arms are at their last sample; choose an earlier start')
        # Union of shifted source knots: preserves both original timings and
        # exact endpoints, without retiming the faster/shorter demonstration.
        times = sorted({0., self.duration} | {
            t-start for p, start in zip(self.players, self.starts)
            for t in p.times if t > start})
        rows = []
        for i, t in enumerate(times):
            q, info = self.sample(t)
            masks = [False, False]
            if i+1 < len(times):
                _, middle = self.sample((t+times[i+1])/2)
                masks = [not m['gap'] for m in middle]
            rows.append(dict(t_s=t, q=q[INDICES].tolist(),
                             source_times_s=[m['source_time_s'] for m in info],
                             interpolate_to_next=masks))
        provenance = {}
        for side, player in zip(('left', 'right'), self.players):
            raw = player.data
            encoded = json.dumps(raw, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
            provenance[side] = dict(path=str(Path(sources[side]).resolve()),
                canonical_json_sha256=hashlib.sha256(encoded).hexdigest(),
                duration_s=player.duration, quality=raw.get('quality', 'unknown'),
                gaps=raw.get('gaps', []), invalid_samples=raw.get('invalid_samples', 0))
        return dict(schema=SCHEMA, side='both', created_utc=datetime.now(timezone.utc).isoformat(),
            coordinate_space='joint', position_unit='rad', joint_indices=INDICES,
            joint_names=[URDF_JOINT_NAMES[i] for i in INDICES],
            reference_q31=self.reference.tolist(), reference_policy='left recording non-arm joints, display only',
            sources=provenance, start_times_s=dict(zip(('left', 'right'), self.starts)),
            time_policy='source_time = start + common_time; speed 1x; hold at end',
            duration_s=self.duration, sample_count=len(rows), samples=rows,
            trajectory_validated=False,
            note='Derived alignment, not simultaneous acquisition. q14 only; measured dq is not '
                 'reused as trajectory velocity. Per-arm interpolation masks preserve source gaps. '
                 'No robot execution, collision check or HOME transition.')

    def save(self, directory, sources):
        data = self.export(sources)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/f'ready_both_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.json'
        with path.open('x') as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        return path


class AlignedPlayback:
    def __init__(self, data):
        from igris_core import URDF_JOINT_NAMES
        if data.get('schema') != SCHEMA or data.get('joint_indices') != INDICES:
            raise ValueError('Expected a bimanual READY sequence')
        if data.get('joint_names') != [URDF_JOINT_NAMES[i] for i in INDICES]:
            raise ValueError('Invalid bimanual joint order')
        if data.get('coordinate_space') != 'joint' or data.get('position_unit') != 'rad':
            raise ValueError('Expected joint-space radians')
        rows = data['samples']
        self.times = [r['t_s'] for r in rows]
        self.q = np.asarray([r['q'] for r in rows], dtype=float)
        self.reference = np.asarray(data['reference_q31'], dtype=float)
        self.masks = [r['interpolate_to_next'] for r in rows]
        if (len(rows) < 2 or self.times[0] != 0 or not np.isfinite(self.times).all()
                or not (np.diff(self.times) > 0).all()
                or self.q.shape != (len(rows), 14) or not np.isfinite(self.q).all()
                or self.reference.shape != (31,) or not np.isfinite(self.reference).all()
                or any(len(m) != 2 or any(type(b) is not bool for b in m) for m in self.masks)):
            raise ValueError('Invalid bimanual samples')
        self.duration = self.times[-1]
        self.data = data

    def sample(self, cursor):
        if not np.isfinite(cursor):
            raise ValueError('Playback time must be finite')
        cursor = float(np.clip(cursor, 0., self.duration))
        i = max(0, bisect.bisect_right(self.times, cursor)-1)
        q = self.q[i].copy()
        gap = False
        if i+1 < len(self.times) and cursor > self.times[i]:
            alpha = (cursor-self.times[i])/(self.times[i+1]-self.times[i])
            for side, interpolate in enumerate(self.masks[i]):
                arm = slice(side*7, (side+1)*7)
                if interpolate:
                    q[arm] = (1-alpha)*q[arm]+alpha*self.q[i+1, arm]
                else:
                    gap = True
        q31 = self.reference.copy()
        q31[INDICES] = q
        return q31, i, gap
