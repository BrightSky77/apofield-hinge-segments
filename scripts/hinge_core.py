"""Shared core for the hinge-boundary experiments.

For one chain (holo, apo aligned Ca coordinates, chain ids) compute the residual Ca RMSD after fitting
K rigid, sequence-contiguous segments to the true apo, with boundaries from
  equal  : equal-length blocks (ApoField's initial state)
  anm    : holo-only ANM boundaries (lowest modes, DP for the most rigid segments)
  oracle : boundaries chosen with the true apo (upper bound)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import kabsch, hessian
from pilot_partition import seg_sse, residual, equal_blocks
from pilot_hinge import candidates, cost_matrix, dp_all, labels_from, rigid_basis


def anm_cost_fn(holo, cutoff, nmode, eig=None):
    w, v = eig if eig is not None else np.linalg.eigh(hessian(holo, cutoff))
    lam, U = w[6:6 + nmode], v[:, 6:6 + nmode]
    if lam[0] < 1e-6:
        raise ValueError("extra zero mode (disconnected network)")
    UW = U / np.sqrt(lam)

    def f(s, e):
        seg = UW[3 * s:3 * e]
        q = rigid_basis(holo[s:e])
        return float((seg ** 2).sum() - ((q.T @ seg) ** 2).sum())
    return f


def fit_rmsd(holo, apo, lab):
    return float(np.sqrt(residual(holo, apo, lab) / len(holo)))


def run_chain(holo, apo, ch, Ks=(12,), step=5, anm_configs=((13.0, 20),)):
    """Returns dict with rmsd, and for each K: equal, oracle, and anm under each (cutoff, nmode)."""
    L = len(holo); kmax = max(Ks)
    out = dict(n=L, n_chains=len(set(ch)), rmsd=float(np.sqrt(((holo - apo) ** 2).sum(1).mean())))
    cand, breaks = candidates(ch, step)
    co = cost_matrix(cand, breaks, lambda s, e: seg_sse(holo[s:e], apo[s:e]))
    dpo, argo = dp_all(co, kmax)
    for k in Ks:
        out[f"equal_K{k}"] = fit_rmsd(holo, apo, equal_blocks(ch, max(k, len(set(ch)))))
        out[f"oracle_K{k}"] = fit_rmsd(holo, apo, labels_from(dpo, argo, cand, k, L))
    eig_cache = {}
    for cutoff, nmode in anm_configs:
        tag = f"c{int(cutoff)}_m{nmode}"
        try:
            if cutoff not in eig_cache:
                eig_cache[cutoff] = np.linalg.eigh(hessian(holo, cutoff))
            ca = cost_matrix(cand, breaks, anm_cost_fn(holo, cutoff, nmode, eig_cache[cutoff]))
            dpa, arga = dp_all(ca, kmax)
            for k in Ks:
                out[f"anm_K{k}_{tag}"] = fit_rmsd(holo, apo, labels_from(dpa, arga, cand, k, L))
        except Exception:
            for k in Ks:
                out[f"anm_K{k}_{tag}"] = np.nan
    return out
