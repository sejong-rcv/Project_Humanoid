# CycloneDDS configuration

This directory contains only the checked-in CycloneDDS XML profiles used by
the direct Python transport. The XML controls the network interface and peer
discovery; it does not install or load a manufacturer SDK.

`igris_core` can optionally use the separately maintained `igris-pyroki`
package as a command-time FK/self-collision guard. It is intentionally not a
base dependency because PyRoki/JAX has a different dependency set. Install
the matching PyRoki package and dependencies in the same Python environment
before selecting `motion.safety = "pyroki"`.

The ten manufacturer parallel-link safe-set polygons are packaged under
`igris_core/data/safe_set_polygons/`. They are copied from the deployed
controller profile and checked before every LowCmd trajectory sample. The
local preflight contracts each polygon toward its arithmetic-mean center with
the conservative HARD coefficient 0.95 and rejects an out-of-polygon target;
it does not replace the controller's final CLIP/SATURATE gate. WalkV5-specific
ankle SATURATE/SOFT behavior is intentionally left to that controller rather
than guessed in this SDK-neutral preflight.

To disable the optional PyRoki/SDK-neutral safety layer for a controlled
experiment, set `safety = "none"`; manufacturer scalar and polygon command
preflight checks remain enabled.

Install the package from its root with the CycloneDDS extra:

```bash
python -m pip install -e '.[dds]'
```
