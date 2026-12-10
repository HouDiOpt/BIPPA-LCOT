"""Exact duplicate presolve with product bounds U = kappa a b^T.

Detection and reduction are dup.py's on the instance without its bound. Merging duplicate rows / columns is exact
under the product bound: the reduced bound is U_CK = kappa A_C B_K = sum of U_ij over the block, the expansion
P_ij = a_i b_j / (A_C B_K) P_CK keeps 0 <= P <= U, and S (hence Theta = max(-S, 0)) is constant on each block.
Dense bounds (cap_u) and 'le' marginals are left unchanged (None)."""
import copy
import numpy as np
import dup


def _unbounded(pb):
    q = copy.copy(pb); q.cap_product = 0.; return q


def detect(pb):
    if len(pb.cap_u) or pb.marginal_sense != 'eq': return None
    return dup.detect(_unbounded(pb) if pb.cap_product else pb)


def reduced(pb, rcls, ccls):
    red = dup.Reduced(_unbounded(pb) if pb.cap_product else pb, rcls, ccls)
    red.pb = pb; red.red.cap_product = pb.cap_product
    return red


def certificate(d, pt):
    """Dense FP64 certificate of a full point on the original bounded model d (engine.Model), benchmark convention
    Theta = max(-S, 0), as FreeSet.stats(dense=True)."""
    xp = d.xp; cm = d.cmax; m, n, R = d.m, d.n, d.R
    P = xp.asarray(pt['P']); A = xp.asarray(pt['alpha']) / cm; B = xp.asarray(pt['beta']) / cm
    XR = xp.asarray(pt['w'][d.rw['owner']]).ravel() / cm if d.rw is not None else xp.zeros(m)
    W = np.array([float(xp.asarray(pt['w'][u['owner']]).ravel()[0]) for u in d.scal]) / cm
    em = float(xp.linalg.norm(xp.concatenate((P.sum(1) - d.a, P.sum(0) - d.b)))) / d.abnorm
    side2 = rhs2 = sign2 = 0.; dobj = -cm * float(d.a @ A + d.b @ B); po = 0.; theta = 0.; val = np.zeros(R)
    rwv = xp.zeros(m) if d.rw is not None else None
    for s in range(0, m, 512):
        e = min(m, s + 512); Pb = P[s:e]
        po += float((d.Cb(s, e) * Pb).sum())
        for r in range(R): val[r] += float((d.Db(r, s, e) * Pb).sum())
        if rwv is not None: rwv[s:e] = (d.Gb(s, e) * Pb).sum(1)
        Sb = d.S(s, e, A, B, XR, W); theta += float((d.Ub(s, e) * xp.maximum(-Sb, 0.)).sum()); del Sb
    if d.rw is not None:
        rw = d.rw; res = rwv - rw['rhs']; viol = xp.maximum(res, 0) if rw['le'] else res
        side2 += float(viol @ viol); rhs2 += float(rw['rhs'] @ rw['rhs']); xro = cm * XR; dobj -= float(rw['rhs'] @ xro)
        if rw['le']: sign2 += float(xp.sum(xp.minimum(xro, 0) ** 2))
    if R:
        res = val - d.rv; viol = np.where(d.lev, np.maximum(res, 0), res); side2 += float(viol @ viol); rhs2 += float(d.rv @ d.rv)
        Wo = cm * W; dobj -= float(d.rv @ Wo); sign2 += float(np.sum(np.where(d.lev, np.minimum(Wo, 0), 0) ** 2))
    po *= cm; dobj -= cm * theta; es = np.sqrt(side2) / (1 + np.sqrt(rhs2))
    ed = np.sqrt(sign2) / (1 + d.cost_norm); eg = abs(po - dobj) / (1 + abs(po) + abs(dobj)); ep = max(em, es)
    return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg))
