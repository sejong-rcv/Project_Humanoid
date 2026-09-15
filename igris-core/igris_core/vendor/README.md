# Bundled SDK wheel

`igris_c_sdk-2.1.0.post1-cp312-cp312-linux_x86_64.whl` is the Ubuntu 22.04
compatibility wheel used by the manufacturer's Python 3.12 environment and
by `igris_core.sdk_backend`. It is checked into this repository so a clone
does not depend on an absolute path in another workspace or on a package
index.

The official `2.1.0.post2` wheel was intentionally not selected here: its
native extension requires `GLIBC_2.38`, while this host and the manufacturer's
Ubuntu 22 runtime provide glibc 2.35. The selected compatibility wheel has a
maximum glibc requirement of 2.34 and imports on the target environment.

The wheel contains a CPython 3.12 Linux x86_64 extension. It still requires
the manufacturer's Python 3.12 runtime and the robot's CycloneDDS network
configuration; checking in the wheel does not make the native binary
cross-platform.

`igris_core` can optionally use the separately maintained `igris-pyroki`
package as a command-time FK/self-collision guard. It is intentionally not a
base dependency of the SDK wheel because PyRoki/JAX has a different dependency
set. Install the matching `igris_pyroki-*.whl` (and its PyRoki dependencies) in
the same Python environment before selecting `motion.safety = "pyroki"`.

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

Run `../scripts/bootstrap.sh` from this directory's parent package, with
`IGRIS_PYTHON` pointing to the manufacturer's Python executable when the
system default is not that environment:

```bash
IGRIS_PYTHON=/path/to/igris_c_sdk_public/python/.pixi/envs/default/bin/python \
  ./scripts/bootstrap.sh
```

The SHA256 pin is recorded in `SHA256SUMS`.
