"""Continuous joint trajectory for Motion, with no transport or robot I/O."""
import math
import numpy as np


class JointTrajectory:
    """Quintic spline across a complete trajectory, at rest at both endpoints.

    Unlike a chain of servo calls, interior waypoints do not force a stop.
    SciPy is loaded only for this optional trajectory API.
    """
    def __init__(self, times, positions):
        from scipy.interpolate import make_interp_spline
        self.times = np.array(times, dtype=float, copy=True)
        self.positions = np.array(positions, dtype=float, copy=True)
        if (self.times.ndim != 1 or len(self.times) < 6 or
                self.positions.shape != (len(self.times),31) or
                not np.isfinite(self.times).all() or not np.isfinite(self.positions).all() or
                self.times[0] != 0 or np.any(np.diff(self.times) <= 0)):
            raise ValueError('trajectory requires >=6 increasing times from zero and finite (N,31) q')
        zero = np.zeros(31)
        self._curve = make_interp_spline(self.times, self.positions, k=5,
            bc_type=([(1,zero),(2,zero)],[(1,zero),(2,zero)]))
        self.duration_s = float(self.times[-1])

    def sample(self, seconds, derivative=0):
        t = np.asarray(seconds)
        if not np.isfinite(t).all() or np.any(t<0) or np.any(t>self.duration_s+1e-9):
            raise ValueError('sample time outside trajectory')
        return self._curve(np.clip(t,0,self.duration_s), nu=derivative)

    def derivative_bound(self, order, indices):
        from scipy.interpolate import PPoly
        maxima = []
        for index in indices:
            polynomial = PPoly.from_spline((self._curve.t,self._curve.c[:,index],5)).derivative(order)
            roots = polynomial.derivative().roots(extrapolate=False)
            roots = roots[np.isfinite(roots) & (roots>=0) & (roots<=self.duration_s)]
            breaks = self._curve.t[(self._curve.t>=0) & (self._curve.t<=self.duration_s)]
            points = np.r_[breaks, roots]
            maxima.append(np.abs(polynomial(points)).max())
        return float(max(maxima))

    def check_position_limits(self, lower, upper, indices):
        """Check polynomial extrema, including between the 100 Hz samples."""
        from scipy.interpolate import PPoly
        for index in indices:
            curve = PPoly.from_spline((self._curve.t,self._curve.c[:,index],5))
            roots = curve.derivative().roots(extrapolate=False)
            roots = roots[np.isfinite(roots) & (roots>=0) & (roots<=self.duration_s)]
            values = curve(np.r_[self.times, roots])
            if values.min()<lower[index]-1e-9 or values.max()>upper[index]+1e-9:
                raise ValueError(f'trajectory axis {index} outside position limits: '
                                 f'[{values.min():.6f}, {values.max():.6f}] vs '
                                 f'[{lower[index]:.6f}, {upper[index]:.6f}]')

    def retimed(self, factor):
        if not math.isfinite(factor) or factor < 1:
            raise ValueError('retiming factor must be finite and >=1')
        return JointTrajectory(self.times*factor,self.positions)
