"""General-capacity BIPPA, loaded only in the portable API worker.

The frozen sources supply the dense bounded kernel, the BADMM iterations,
and the free-set Bregman proximal point steps. This adapter provides the
capacity representation and original-coordinate checks for general U.
"""
import copy
import math
import time
import types

import numpy as np


def _certificate(cost, a, b, upper, rows, rhs, inequalities, point):
    """Evaluate the original problem in FP64, with zero duals on absent bounds."""
    plan, alpha, beta, dual = (point[k] for k in ("P", "alpha", "beta", "w"))
    if not all(np.isfinite(v).all() for v in (plan, alpha, beta, dual)):
        return dict(pobj=math.inf, eta_p=math.inf, eta_d=math.inf, eta_g=math.inf,
                    eta_max=math.inf, complementarity_l2=math.inf)
    marginal = np.r_[plan.sum(1) - a, plan.sum(0) - b]
    bound_norm = bound_error = bound_dual_cost = dual_error = 0.
    raw = cost + alpha[:, None] + beta
    side_residual = np.empty(len(rows))
    for i, matrix in enumerate(rows):
        raw += dual[i] * matrix
        side_residual[i] = np.sum(matrix * plan) - rhs[i]
    side_product = dual[inequalities] * side_residual[inequalities]
    complementarity_squared = float(side_product @ side_product)
    side_residual[inequalities] = np.maximum(side_residual[inequalities], 0.)
    for first in range(0, len(a), 128):
        sl = slice(first, first + 128)
        finite = np.isfinite(upper[sl])
        limits = upper[sl][finite]
        bound_norm += float(limits @ limits)
        excess = np.maximum(plan[sl][finite] - limits, 0.)
        bound_error += float(excess @ excess)
        bound_dual = np.maximum(-raw[sl][finite], 0.)
        bound_dual_cost += float(limits @ bound_dual)
        excess_product = bound_dual * (plan[sl][finite] - limits)
        lower_dual = raw[sl].copy()
        lower_dual[finite] += bound_dual
        lower_product = plan[sl] * lower_dual
        complementarity_squared += float(excess_product @ excess_product)
        complementarity_squared += float(np.sum(lower_product ** 2))
        violation = np.minimum(raw[sl][~finite], 0.)
        dual_error += float(violation @ violation)
    pobj = float(np.sum(cost * plan))
    dobj = -float(a @ alpha + b @ beta + rhs @ dual) - bound_dual_cost
    eta_p = max(
        np.linalg.norm(marginal) / (1 + np.linalg.norm(np.r_[a, b])),
        np.linalg.norm(np.minimum(plan, 0.)) / (1 + np.linalg.norm(plan)),
        np.linalg.norm(side_residual) / (1 + np.linalg.norm(rhs)),
        math.sqrt(bound_error) / (1 + math.sqrt(bound_norm)),
    )
    eta_d = max(math.sqrt(dual_error), np.linalg.norm(np.minimum(dual[inequalities], 0.)))
    eta_d /= 1 + np.linalg.norm(cost)
    eta_g = abs(pobj - dobj) / (1 + abs(pobj) + abs(dobj))
    return dict(pobj=pobj, dobj=dobj, eta_p=float(eta_p), eta_d=float(eta_d),
                eta_g=eta_g, eta_max=max(float(eta_p), float(eta_d), eta_g),
                complementarity_l2=math.sqrt(complementarity_squared))


def _side_projection(side, base, w, deadline):
    """Bounded side-dual projection, with the marginal directions held fixed."""
    k = side.k
    xp = k.xp
    if not k.rows:
        return []
    target = xp.concatenate([row.rhs for row in k.rows])
    le = np.array([row.sense == "le" for row in k.rows])
    le_device = xp.asarray(le)
    count = len(le)

    def evaluate(dual):
        if time.monotonic() >= deadline:
            raise TimeoutError("Dense side projection deadline")
        error = -target.copy()
        hessian = xp.zeros((count, count))
        value = target @ dual
        for start in range(0, k.m, k.block):
            rs = slice(start, min(start + k.block, k.m))
            cs = slice(None)
            matrices = xp.stack([k.side_block(i, rs, cs).ravel() for i in range(count)])
            q = k.qblock(base, rs, cs) - k.lUd[rs]
            z = q - (dual @ matrices).reshape(q.shape)
            upper = k.Ud[rs]
            probability = k.expit(z)
            plan = upper * probability
            value += xp.sum(upper * xp.logaddexp(0., z))
            error += matrices @ plan.ravel()
            hessian += (matrices * (plan * (1. - probability)).ravel()) @ matrices.T
        return error, hessian, float(value)

    dual = xp.concatenate(w)
    dual = xp.where(le_device, xp.maximum(dual, 0.), dual)
    error, hessian, value = evaluate(dual)
    for _ in range(100):
        projected = xp.where(le_device, dual - xp.maximum(dual + error, 0.), -error)
        if float(xp.linalg.norm(projected, ord=xp.inf)) <= 1e-10:
            return [dual[j:j + 1] for j in range(count)]
        host_dual, host_error = k.host(dual), k.host(error)
        active = ~le | (host_dual > 0.) | (host_error > 0.)
        block = k.host(hessian)[np.ix_(active, active)]
        direction = np.zeros(count)
        direction[active] = np.linalg.lstsq(block, host_error[active], rcond=1e-13)[0]
        if not np.isfinite(direction).all() or host_error @ direction <= 0.:
            direction = np.where(active, host_error, 0.)
        radius = 1. + np.linalg.norm(host_dual, ord=np.inf)
        direction = xp.asarray(direction / max(1., np.linalg.norm(direction, ord=np.inf) / radius))
        step = 1.
        for _ in range(32):
            trial = dual + step * direction
            trial = xp.where(le_device, xp.maximum(trial, 0.), trial)
            slope = float(-error @ (trial - dual))
            trial_error, trial_hessian, trial_value = evaluate(trial)
            if slope < 0 and trial_value <= value + 1e-4 * slope + 1e-14 * max(1., abs(value)):
                dual, error, hessian, value = trial, trial_error, trial_hessian, trial_value
                break
            step *= .5
        else:
            raise ArithmeticError("General side projection stalled")
    raise ArithmeticError("General side projection reached its iteration limit")


def _phase_one(problem, working_upper, device, deadline, audit, tol):
    import phase1_cap
    from unified_rule import residual_pair
    from vector import State

    xp = np
    if device == "gpu":
        import cupy as xp
    a, b = problem.a, problem.b
    strict = (np.all(working_upper.sum(1) > a) and np.all(working_upper.sum(0) > b))
    if not strict:
        # Endpoint marginals have no finite log-domain root. The joint
        # free-set engine can approach such endpoints without projecting.
        return dict(P=.5 * working_upper, alpha=np.zeros(len(a)), beta=np.zeros(len(b)),
                    w=[np.zeros(1) for _ in problem.rows]), None, 0, "endpoint margins"

    if not problem.rows and np.all(working_upper > 0.):
        # The original dense-U CPU/GPU kernels and M4Prime iteration.
        engine, cfg, _ = phase1_cap.make(problem, device, grid=False)
    else:
        from roots import project

        cfg = phase1_cap.settings(problem, device)
        engine = phase1_cap.M4(problem, device == "gpu", cfg)
        k = engine.k
        k.Ud = xp.asarray(working_upper)
        k.lUd = xp.log(xp.where(k.Ud > 0., k.Ud, 1.))
        k.finite = True
        k.generic_side34 = True

        def recover(self, q, rs, cs):
            return self.Ud[rs, cs] * self.expit(q - self.lUd[rs, cs])

        def marginal_projection(self, state, target, axis, initial, limit):
            size = self.m if axis == 1 else self.n
            answer = xp.empty(size)
            for start in range(0, size, self.block):
                end = min(size, start + self.block)
                rs = slice(start, end) if axis == 1 else slice(None)
                cs = slice(start, end) if axis == 0 else slice(None)
                q = self.qblock(state, rs, cs) - self.lUd[rs, cs]
                answer[start:end] = project(
                    self, q, self.Ud[rs, cs], target[start:end], initial[start:end], axis, limit
                )
            if self.gpu and getattr(self, "root_failed", None) is not None and int(self.root_failed[0]):
                raise ArithmeticError("Dense marginal projection stalled")
            return answer

        k.recover = types.MethodType(recover, k)
        k.project = types.MethodType(marginal_projection, k)
        engine.side.solve = types.MethodType(_side_projection, engine.side)
        engine.q = State(xp.log(k.a), xp.log(k.b), [xp.zeros(1) for _ in problem.rows])

    k = engine.k

    def point():
        plan = xp.empty(problem.shape)
        for start in range(0, k.m, k.block):
            rs = slice(start, min(start + k.block, k.m))
            cs = slice(None)
            plan[rs] = k.recover(k.qblock(engine.q, rs, cs), rs, cs)
        scale = engine.objective_scale
        return dict(P=plan, alpha=scale * engine.a, beta=scale * engine.b,
                    w=[scale * value for value in engine.w])

    candidate = point()
    residual = audit(candidate)
    engine.last_pair = residual_pair(residual, cfg)
    phase_one_limit = time.monotonic() + .5 * max(0., deadline - time.monotonic())
    best = residual["eta_max"]
    quiet = 0
    reason = None
    while residual["eta_max"] > max(tol, 1e-3) and time.monotonic() < phase_one_limit:
        try:
            engine.step(phase_one_limit)
        except TimeoutError:
            reason = "full-phase time budget"
            break
        except ArithmeticError:
            reason = "side projection stalled"
            break
        if getattr(k, "root_failed", None) is not None and int(k.root_failed[0]):
            reason = "marginal projection stalled"
            break
        trial = point()
        trial_residual = audit(trial)
        if not np.isfinite(trial_residual["eta_max"]):
            reason = "nonfinite"
            break
        candidate, residual = trial, trial_residual
        if residual["eta_max"] < .9 * best:
            best = residual["eta_max"]
            quiet = 0
        else:
            quiet += 1
        if quiet >= 30:
            reason = "no progress"
            break
        engine.adapt(residual)
    if reason is None:
        reason = "switch" if residual["eta_max"] <= max(tol, 1e-3) else "full-phase time budget"
    return candidate, residual, engine.it, reason


def _free_set(problem, working_upper, point, device, audit):
    import engine_cap as engine

    xp = np
    if device == "gpu":
        import cupy as xp
    # Product-capacity C++ pricing assumes kappa*a*b'; the vectorized pricing
    # and the same reduced-variable Newton code accept entrywise capacities.
    engine.CPU_KERNELS = False
    engine.SCREEN_FAST = False

    class DenseModel(engine.Model):
        def Ub(self, start, end):
            return self.upper[start:end]

        def entries(self, rows, cols):
            cost, side, rowwise, _ = super().entries(rows, cols)
            return cost, side, rowwise, self.upper[rows, cols]

    class DenseFreeSet(engine.FreeSet):
        def __init__(self, model, seed):
            started = time.monotonic()
            self.d, self.xp, self.gpu = model, xp, device == "gpu"
            self.fused = self.gpu
            self.m, self.n, self.hasG = model.m, model.n, False
            cm = model.cmax
            self.A = xp.asarray(seed["alpha"]) / cm
            self.B = xp.asarray(seed["beta"]) / cm
            self.W = np.asarray([float(w[0]) for w in seed["w"]]) / cm
            self.XR = xp.zeros(self.m)
            self.tau, self.s_cut = engine.TAU, np.inf
            allowed = model.upper > 0.
            reduced_cost = model.S(0, self.m, self.A, self.B, self.XR, self.W)
            ratio = xp.asarray(seed["P"]) / xp.where(allowed, model.upper, 1.)
            low = (reduced_cost > self.tau) & (ratio < engine.DELTA_B)
            high = (reduced_cost < -self.tau) & (ratio > 1. - engine.DELTA_B)
            free = allowed & ~(low | high)
            score = xp.where(allowed, xp.abs(reduced_cost), xp.inf)
            free[xp.arange(self.m), score.argmin(1)] = True
            free[score.argmin(0), xp.arange(self.n)] = True
            free &= allowed
            self.up = allowed & high & ~free
            keys = xp.flatnonzero(free.ravel())
            ratio = xp.clip(ratio.ravel()[keys], np.exp(-engine.ZCAP), 1. - 1e-13)
            self.set_keys(keys, xp.log(ratio) - xp.log1p(-ratio))
            self.fixed_sums()
            self.unfixed = self.fix_infeasible()
            self.screen_seconds = time.monotonic() - started
            self.rho, self.it, self.last = 1., 0, 1.

        def _add(self, mask):
            keys = xp.flatnonzero(mask.ravel())
            if not keys.size:
                return 0
            old_upper = self.up.ravel()[keys].copy()
            self.up.ravel()[keys] = False
            joined = xp.concatenate((self.keys, keys))
            order = xp.argsort(joined)
            q = xp.concatenate((self.q, xp.where(old_upper, engine.ZCAP, -engine.ZCAP)))
            self.set_keys(joined[order], q[order])
            self.fixed_sums()
            return int(keys.size)

        def fix_infeasible(self):
            capacity_rows, capacity_cols = self.rowsum(self.u), self.colsum(self.u)
            rows = (self.ar <= 0.) | (self.ar >= capacity_rows)
            cols = (self.br <= 0.) | (self.br >= capacity_cols)
            mask = (rows[:, None] | cols) & (self.d.upper > 0.)
            mask[self.Fi, self.Fj] = False
            return self._add(mask)

        def repair(self, shrink=False, price=True):
            if not price:
                return 0, 0, 0.
            s = self.d.S(0, self.m, self.A, self.B, self.XR, self.W)
            wrong = xp.where(self.up, s > engine.REPAIR, s < -engine.REPAIR)
            wrong &= self.d.upper > 0.
            wrong[self.Fi, self.Fj] = False
            largest = float(xp.max(xp.where(wrong, xp.abs(s), 0.)))
            added = self._add(wrong)
            if added:
                self.unfixed += self.fix_infeasible()
            return added, 0, -largest

        def stats(self, dense=False):
            return audit(self.point()) if dense else super().stats()

    # The base model constructs cost and side operators; all capacity reads
    # in the reduced Newton algorithm go through the two overridden methods.
    proxy = copy.copy(problem)
    proxy.cap_product = 1.
    model = DenseModel(proxy, xp)
    model.upper = xp.asarray(working_upper)
    return DenseFreeSet(model, point), engine


def solve(problem, upper, tol, time_limit, device, *, log, phase_done):
    """Return the host plan, original-coordinate duals and driver report."""
    from lcot_bench.model import Cost

    start = time.monotonic()
    deadline = start + time_limit
    a, b = problem.a, problem.b
    cost = problem.cost.block(0, len(a))
    matrices = [row.data["M"][0] for row in problem.rows]
    rhs = np.array([row.rhs[0] for row in problem.rows])
    inequalities = np.array([row.sense == "le" for row in problem.rows], dtype=bool)
    # Every feasible entry is at most min(a_i,b_j), so this strict replacement
    # preserves the feasible set. The final certificate uses the original U.
    working_upper = np.where(np.isfinite(upper), upper, 2 * np.minimum(a[:, None], b))
    if np.any(working_upper.sum(1) < a - 1e-14) or np.any(working_upper.sum(0) < b - 1e-14):
        raise ValueError("upper bounds cannot carry the prescribed marginal mass")
    shift = 1. if not np.any(cost) else 0.
    if shift:
        problem.cost = Cost("dense", {"C": cost + shift})
    problem.cap_dense = working_upper
    xp = np
    if device == "gpu":
        import cupy as xp

    def host(point):
        transfer = xp.asnumpy if xp is not np else np.asarray
        return dict(P=transfer(point["P"]), alpha=transfer(xp.asarray(point["alpha"])) + shift,
                    beta=transfer(xp.asarray(point["beta"])),
                    w=np.array([float(v[0]) for v in point["w"]]))

    def audit(point):
        return _certificate(cost, a, b, upper, matrices, rhs, inequalities, host(point))

    phase_start = time.monotonic()
    point, residual, iterations, reason = _phase_one(problem, working_upper, device, deadline, audit, tol)
    phase_end = time.monotonic()
    phase = dict(iterations=iterations, seconds=phase_end - phase_start,
                 eta=None if residual is None else residual["eta_max"], reason=reason)
    needs_reduced = residual is None or residual["eta_max"] > tol
    stage = {}
    reduced_seconds = 0.0
    if phase_done is not None:
        phase_done(phase, needs_reduced)
    if needs_reduced and time.monotonic() < deadline:
        free, engine = _free_set(problem, working_upper, point, device, audit)
        _, stage = engine.run(free, tol, deadline, log)
        point = free.point()
        reduced_seconds = time.monotonic() - phase_end
    elif needs_reduced:
        stage["stop"] = "deadline"
    final_point = host(point)
    residual = _certificate(cost, a, b, upper, matrices, rhs, inequalities, final_point)
    finish = time.monotonic()
    # Preserve the dense path's budget check through the final certificate.
    within_budget = finish <= deadline
    report = dict(internal=residual, certified=within_budget and residual["eta_max"] <= tol,
                  total_seconds=finish - start, phase1=phase, stage=stage,
                  stage_seconds=reduced_seconds,
                  newton=sum(row["newton"] for row in log), pcg=sum(row["pcg"] for row in log),
                  deadline_stop=stage.get("stop") == "deadline" or not within_budget)
    if "nF" in stage:
        report["free_fraction"] = stage["nF"] / (len(a) * len(b))
    plan = final_point.pop("P")
    return plan, final_point, report
