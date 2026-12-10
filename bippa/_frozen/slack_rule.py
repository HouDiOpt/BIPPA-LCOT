"""Shared slack rule for the full phase (Phase I) side roots.

SLACK_P1 enables the slack kernel in Phase I.

Code sign: a route's scaled side multiplier x enters the plan exponent as -x * A_l (x >= 0 for an active <= row
under the frozen method). With slacks, x is free and row l reads A_l(P(x)) + s_l(x) = c_l with

    s_l(x) = s_l^k * exp(-x_l / gamma_l),      d s_l / d x_l = -s_l / gamma_l,

the side residual f_l(x) = A_l(P(x)) + s_l(x) - c_l is strictly decreasing in x_l, so each root is unique.
x is the INCREMENT of the multiplier in this solve (the route's base already holds earlier shifts), hence the
mirror update after each accepted solve is log s^{k+1} = log s^k - x / gamma (commit).

Shared rules (one for every problem):
  gamma_l = 0.01 ||C||_inf / ||A_l||_inf, both measured as the coefficients of the route's plan exponent
            (C as the coefficient of the accumulated step T, A_l as the coefficient of x_l);
  V_l     = c_l - sum_i a_i min_j A_l(i,j)        (row-wise row i: c_i - a_i min_j g_ij), floored at 1e-12 (1 + |c_l|);
  s^0_l   = max(c_l - A_l(P^0), DELTA0 * V_l)  (DELTA0 = 1e-4, same as the reduced phase),    P^0 = the plan at the first solve's base with x = 0.
"""
import os

DELTA0 = 1e-4       # s0 floor factor (shared with the reduced S0_DELTA)
GAMMA_FACTOR = 0.01  # gamma = GAMMA_FACTOR ||C|| / ||A_l||
FLOOR = 1e-12      # mirror floor: log s >= log(FLOOR * V) after each commit (prevents mirror memory)


SLACK_P1 = True   # slack kernel in Phase I


def enabled():
    return SLACK_P1


def scale_v(xp, c, rowmin_sum):
    """V = c - sum_i a_i min_j A(i,j), floored."""
    return xp.maximum(c - rowmin_sum, 1e-12 * (1 + xp.abs(c)))


class RowSlack:
    """Mirror state of the slacks of one family of inequality rows (vector over the rows of the family)."""

    def __init__(self, xp, c, lhs0, V, gamma, delta0=DELTA0):
        self.xp = xp
        self.gamma = GAMMA_FACTOR * xp.asarray(gamma, dtype=float) * xp.ones_like(xp.asarray(c, dtype=float))
        self.log_s = xp.log(xp.maximum(xp.asarray(c, dtype=float) - lhs0, delta0 * V))
        self.log_floor = xp.log(FLOOR * V) * xp.ones_like(self.log_s)
        self.solves = 0; self.max_abs_f = 0.0; self.max_iters = 0; self.negative = 0
        self.min_x_over_gamma = 0.0; self.floored = 0

    def value(self, x):
        return self.xp.exp(self.log_s - x / self.gamma)

    def deriv(self, x):
        return -self.value(x) / self.gamma

    def commit(self, x, abs_f=None, iters=None):
        """Mirror update after an accepted solve; optional root statistics for the run report."""
        xp = self.xp
        raw = self.log_s - x / self.gamma
        self.floored += int(xp.sum(raw < self.log_floor))
        self.log_s = xp.maximum(raw, self.log_floor)
        self.solves += 1; self.negative += int(xp.sum(x < 0))
        self.min_x_over_gamma = min(self.min_x_over_gamma, float(xp.min(x / self.gamma)))
        if abs_f is not None: self.max_abs_f = max(self.max_abs_f, float(xp.max(xp.abs(abs_f))))
        if iters is not None: self.max_iters = max(self.max_iters, int(iters))

    def report(self):
        return dict(solves=self.solves, max_abs_f=self.max_abs_f, max_iters=self.max_iters, negative_multipliers=self.negative,
                    min_x_over_gamma=self.min_x_over_gamma, floored=self.floored,
                    min_log_s_over_V=float(self.xp.min(self.log_s - self.log_floor)) + float(self.xp.log(FLOOR)))


REPORTS = {}


def register(name, state):
    """Routes register their RowSlack (diagnostic summaries)."""
    REPORTS[name] = state

