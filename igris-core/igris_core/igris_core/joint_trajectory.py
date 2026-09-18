"""Continuous joint trajectory for Motion, with no transport or robot I/O."""
import math
import numpy as np


class OnlineJointTrajectory:
    """Causal C3 segments with an optional moving endpoint and a stopping tail.

    Preserve q, velocity, acceleration and jerk when replacing a segment.
    Moving targets pass through at the supplied velocity; missing updates run
    the precomputed braking tail, then hold. Limits and collision checks remain
    the executor's responsibility. All times use the caller's single clock.
    """
    _endpoint_inverse = np.array([[35., -15., 2.5, -1/6],
                                  [-84., 39., -7., .5],
                                  [70., -34., 6.5, -.5],
                                  [-20., 10., -2., 1/6]])
    def __init__(self, position):
        q = np.array(position, dtype=float, copy=True)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError('finite (31,) initial position required')
        self.start_s = 0.
        self.duration_s = 1.
        self.coefficients = np.zeros((8, 31))
        self.coefficients[0] = q
        self.stop_coefficients = self.coefficients.copy()

    @classmethod
    def _segment(cls, start, end, duration):
        c = np.zeros((8, 31))
        c[:4] = start * np.array([1., duration, duration**2/2, duration**3/6])[:, None]
        residual = end * np.array([1., duration, duration**2, duration**3])[:, None]
        residual -= np.array([c[:4].sum(axis=0), c[1]+2*c[2]+3*c[3],
                              2*c[2]+6*c[3], 6*c[3]])
        c[4:] = cls._endpoint_inverse @ residual
        return c

    def _evaluate(self, coefficients, elapsed, derivative):
        u = np.clip(elapsed/self.duration_s, 0., 1.)
        c = coefficients.copy()
        for _ in range(derivative):
            c = c[1:] * np.arange(1, len(c))[:, None] / self.duration_s
        return np.polynomial.polynomial.polyval(u, c).T

    def sample(self, seconds, derivative=0):
        t = np.asarray(seconds, dtype=float)
        if (not np.isfinite(t).all() or np.any(t < self.start_s-1e-9)
                or derivative not in (0, 1, 2, 3)):
            raise ValueError('finite time after segment start and derivative 0..3 required')
        elapsed = t-self.start_s
        value = self._evaluate(self.coefficients, elapsed, derivative)
        if np.any(elapsed > self.duration_s):
            stopped = self._evaluate(self.stop_coefficients, elapsed-self.duration_s, derivative)
            value = np.where((elapsed > self.duration_s)[..., None], stopped, value)
        if derivative:
            value = np.where((elapsed >= 2*self.duration_s)[..., None], 0., value)
        return value

    def retarget(self, seconds, position, duration_s, *, velocity=None):
        target = np.asarray(position, dtype=float)
        velocity = np.zeros(31) if velocity is None else np.asarray(velocity, dtype=float)
        if (target.shape != (31,) or not np.isfinite(target).all()
                or velocity.shape != (31,) or not np.isfinite(velocity).all()
                or not math.isfinite(duration_s) or duration_s <= 0):
            raise ValueError('finite (31,) target/velocity and positive duration required')
        start = np.array([self.sample(seconds, d) for d in range(4)])
        h = float(duration_s)
        end = np.zeros((4, 31)); end[0] = target; end[1] = velocity
        stopped = np.zeros((4, 31)); stopped[0] = target + .5*h*velocity
        self.coefficients = self._segment(start, end, h)
        self.stop_coefficients = self._segment(end, stopped, h)
        self.start_s = float(seconds); self.duration_s = h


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
