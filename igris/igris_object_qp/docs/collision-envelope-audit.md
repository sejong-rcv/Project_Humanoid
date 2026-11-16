# Collision envelope inspection (no geometry changes yet)

## Follow-up: torso enlargement

Torso's three radii were increased from 0.112 to 0.130 m following user approval.
Centers, arm shapes, pair list and 5 mm constraint are unchanged. This adds
18 mm of radial coverage but leaves approximately 20.64 mm maximum uncovered
torso vertex distance in the original audit; it is not a complete mesh envelope.
Offline current EE-center/no-roll mode: 200/200 steps accepted, final min sphere
distance 5.00017 mm; 37 focused tests passed. Trace:
outputs/torso_130mm_20260918.jsonl. No hardware actuation. Prior audit below
describes the old 0.112 m model, not the enlarged model.

Static visual-mesh vertex audit: outputs/collision_envelope_audit_20260918.json.
Torso has three 112 mm-radius spheres; maximum uncovered local mesh-vertex
distance is 38.64 mm. Each forearm has one 50 mm-radius sphere for approximately
249 mm mesh length; maximum uncovered vertex distance is 83.26 mm.
Upper-arm maximum uncovered distance is 23.38 mm. Shoulder/elbow brackets have
no dedicated sphere entries; coverage from neighboring link spheres is not
evaluated by this local-link audit. Vertex fractions are NOT surface-area or
collision-success metrics. Whole mesh coverage is not proven.

Torso/upper-arm and torso/forearm pairs are present in the active set (156 total
pairs). Primary evidence is undercoverage, not absence of those pairs.
Preview displays the model's actual radii and FK centers, highlighting the
nearest active torso/arm pair. It uses compute_self_collision_distance, not a
replacement distance formula (the latter differed by about 1.6 micrometers
because of numerical implementation details). Displayed target and internal
QP distances are reported separately. Updates are limited to 10 Hz.

No collision geometry, margin, constraints or approved control mapping changed.
Geometry refitting and validation remain outstanding; larger radii alone may
create false-positive collisions at articulations. This is inspection evidence,
not a collision fix or hardware safety validation.
