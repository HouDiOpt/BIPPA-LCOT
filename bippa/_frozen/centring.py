"""Side-row centring for the bounded-kernel (finite U) Phase I routes.

For a scalar side row <D,P> (<=,=) d the engine works with the (a,b)-weighted
double-centred row

    D' = D - r 1^T - 1 c^T + mu,  r = D b,  c = D^T a,  mu = a^T D b,  d' = d - mu,

and for a rowwise row e_i g^T (one multiplier per source) with the
row-direction centred row g' = g - (b^T g) 1, d'_i = d_i - a_i b^T g. Both are
equivalent to the original rows on the transportation polytope
(P 1 = a, P^T 1 = b, sum a = sum b = 1).

The engine state and duals live in centred coordinates. Since q enters as
la 1^T + 1 lb^T + sum_j sw_j D_j - T C, every centred state has an exact
original-coordinate image with the same P:

    scalar:   la <- la - sum_j sw_j (r_j - mu_j),  lb <- lb - sum_j sw_j c_j,
    rowwise:  la <- la - (b^T g) sw,

and the same maps send the multipliers (alpha, beta) to the original model,
with the side multipliers w unchanged. original(en) presents the engine in
these coordinates; every evaluation, balance statistic and returned point is
computed inside it, so certificates and eta values refer to the original LP.

Scope: the generic multiple-scalar-row route and the rowwise routes when U is
finite. Unbounded routes are unchanged.
"""
import contextlib


def install(en):
    """Centre the side rows of a bounded vector engine in place; return a summary."""
    k = getattr(en, 'k', None)
    if k is None or not getattr(k, 'finite', False) or not getattr(k, 'rows', None):
        return dict(active=False, reason='unbounded or no side rows')
    xp = k.xp
    if getattr(k, 'generic_side34', False):
        original = k.side_block
        shifts = []
        for j, row in enumerate(k.rows):
            r = xp.empty(k.m); c = xp.zeros(k.n)
            for s in range(0, k.m, k.block):
                rs = slice(s, min(s + k.block, k.m)); M = original(j, rs, slice(None))
                r[rs] = M @ k.b; c += k.a[rs] @ M
            mu = float(k.a @ r)
            shifts.append((r - mu, c, mu))
            row.rhs_original = row.rhs.copy(); row.rhs = row.rhs - mu

        def centred(j, rs, cs):
            rp, c, _ = shifts[j]
            return original(j, rs, cs) - rp[rs, None] - c[None, cs]
        k.side_block = centred
        k.centring = dict(kind='scalar', shifts=shifts, original=original, centred=centred)
        return dict(active=True, kind='scalar (a,b)-weighted double centring', rows=len(shifts),
                    mu=[mu for _, _, mu in shifts])
    if len(k.rows) == 1 and k.rows[0].kind == 'rowwise':
        row = k.rows[0]
        s = float(k.b @ row.data['V'][:, 0])
        if s == 0.:
            return dict(active=False, kind='rowwise row-direction centring', bTg=0.)
        row.V_original = row.data['V']; row.rhs_original = row.rhs
        row.V_centred = row.data['V'] - s; row.rhs_centred = row.rhs - s * k.a
        row.data['V'] = row.V_centred; row.rhs = row.rhs_centred
        k.centring = dict(kind='rowwise', shift=s, row=row)
        return dict(active=True, kind='rowwise row-direction centring', bTg=s)
    return dict(active=False, reason='route without centring (single scalar row)')


def original_duals(en):
    """(alpha, beta) of the original model from the centred engine duals."""
    k = en.k; spec = getattr(k, 'centring', None)
    if spec is None:
        return en.a, en.b
    if spec['kind'] == 'rowwise':
        return en.a - spec['shift'] * en.w[0], en.b
    a = en.a.copy(); b = en.b.copy()
    for (rp, c, _), w in zip(spec['shifts'], en.w):
        a -= w[0] * rp; b -= w[0] * c
    return a, b


def _original_state(en):
    k = en.k; spec = k.centring; q = en.q
    if spec['kind'] == 'rowwise':
        return q.shifted(a=-spec['shift'] * q.sw[0])
    la = q.la.copy(); lb = q.lb.copy()
    for (rp, c, _), sw in zip(spec['shifts'], q.sw):
        la -= sw[0] * rp; lb -= sw[0] * c
    return type(q)(la, lb, q.sw, q.T, q.anchor)


@contextlib.contextmanager
def original(en):
    """Temporarily present the engine in original-row coordinates (same plan P)."""
    k = getattr(en, 'k', None); spec = getattr(k, 'centring', None)
    if spec is None:
        yield; return
    q0, a0, b0 = en.q, en.a, en.b
    en.q = _original_state(en); en.a, en.b = original_duals(en)
    if spec['kind'] == 'rowwise':
        row = spec['row']; row.data['V'] = row.V_original; row.rhs = row.rhs_original
    else:
        k.side_block = spec['original']
        for row in k.rows:
            row.rhs_centred = row.rhs; row.rhs = row.rhs_original
    try:
        yield
    finally:
        en.q, en.a, en.b = q0, a0, b0
        if spec['kind'] == 'rowwise':
            row.data['V'] = row.V_centred; row.rhs = row.rhs_centred
        else:
            k.side_block = spec['centred']
            for row in k.rows:
                row.rhs = row.rhs_centred
