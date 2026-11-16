"""Named robot motion assets; loading does not execute a motion."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .skill_recording import validate


DEFAULT_LIBRARY = Path(__file__).resolve().parents[2] / 'skills'


@dataclass(frozen=True)
class TrajectorySkill:
    name: str
    description: str
    trajectory_path: Path
    recording: dict
    start_condition: str

    @property
    def duration_s(self):
        return float(self.recording['samples'][-1]['t_s'])

    @property
    def start_q31(self):
        return np.asarray(self.recording['samples'][0]['q31'], dtype=float)

    @property
    def end_q31(self):
        return np.asarray(self.recording['samples'][-1]['q31'], dtype=float)

    def check_start(self, observed_q31, *, tolerance_rad):
        """Check positions only; caller supplies its allowed tracking tolerance."""
        q = np.asarray(observed_q31, dtype=float)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError('Expected 31 finite observed joint positions')
        if not np.isfinite(tolerance_rad) or tolerance_rad < 0:
            raise ValueError('Invalid start tolerance')
        if np.max(np.abs(q - self.start_q31)) > tolerance_rad:
            raise ValueError(f'{self.name}: start configuration mismatch')


def list_skills(library=DEFAULT_LIBRARY):
    """List registered names in this checkout's skill library."""
    return tuple(sorted(p.parent.name for p in Path(library).glob('*/skill.json')))


def load_skill(name, *, library=DEFAULT_LIBRARY):
    """Load the complete trajectory, keeping its original validation evidence."""
    library = Path(library)
    if name not in list_skills(library):
        raise ValueError(f'Unknown skill: {name}')
    directory = library / name
    spec = json.loads((directory / 'skill.json').read_text(encoding='utf-8'))
    if (spec['schema'] != 'igris-trajectory-skill-v1' or spec['name'] != name
            or spec['start_condition'] != 'home_zero'):
        raise ValueError('Unsupported trajectory skill definition')
    path = directory / spec['trajectory']
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['sha256']:
        raise ValueError(f'{name}: trajectory checksum mismatch')
    data = validate(json.loads(raw))
    if data.get('units') != 'rad':
        raise ValueError('Trajectory must use radians')
    skill = TrajectorySkill(name, spec['description'], path, data, spec['start_condition'])
    if np.any(skill.start_q31 != 0):
        raise ValueError('HOME trajectory must start with all 31 joints at zero')
    return skill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, default=DEFAULT_LIBRARY)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    show = commands.add_parser('show')
    show.add_argument('name')
    args = parser.parse_args()
    if args.command == 'list':
        for name in list_skills(args.library):
            print(name)
        return
    try:
        skill = load_skill(args.name, library=args.library)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(
        name=skill.name, description=skill.description,
        trajectory_path=str(skill.trajectory_path), start_condition=skill.start_condition,
        duration_s=skill.duration_s, samples=len(skill.recording['samples']),
        end_q31=skill.end_q31.tolist(),
        collision_validated=skill.recording.get('collision_validated', False),
        validation=skill.recording.get('validation', {}),
    ), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
