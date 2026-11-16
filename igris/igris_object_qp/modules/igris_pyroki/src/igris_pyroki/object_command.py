"""Transport-neutral command contract for live object-centric QP."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObjectOperatorCommand:
    q: np.ndarray | None
    source_fresh: bool
    controls_fresh: bool = True
    mode_request: str | None = None
    width_axis: float = 0.
    q_age_s: float | None = None
    controls_age_s: float | None = None

    def __post_init__(self):
        if self.mode_request not in (None,"OBJECT","RAW"):
            raise ValueError("mode_request must be OBJECT, RAW, or None")
        if self.q is not None:
            q=np.asarray(self.q,dtype=float)
            if q.shape!=(31,) or not np.isfinite(q).all():raise ValueError("finite q31 required")
            object.__setattr__(self,"q",q.copy())
        if not np.isfinite(self.width_axis):raise ValueError("finite width axis required")
        object.__setattr__(self,"width_axis",float(np.clip(self.width_axis,-1.,1.)))
