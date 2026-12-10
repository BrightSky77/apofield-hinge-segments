"""Same 125 antibody-antigen bodies. Two questions about "cut segments at hinges":
(A) Is the motion hinge-like?  Residual RMSD when the oracle (knows apo) may use only K = 1,2,3,4,6,12 contiguous segments,
    and how concentrated the displacement is in few residues.
(B) Can the cut positions be predicted from the holo structure alone with a classical method?
    'anm_pred': choose K contiguous segments that are most rigid under the 20 lowest ANM modes of the holo body
    (weights 1/eigenvalue; TLSMD / quasi-rigid-domain style, no apo used), then score with the true apo.
Compared with equal blocks (no information) and the oracle cut (upper bound).
usage: pilot_hinge.py PDB_DIR PILOT_CSV OUT_CSV
"""
import sys, os, csv, difflib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import kabsch, hessian
from pilot_partition import load_chain, seg_sse, residual, equal_blocks

KS, K, STEP, NMODE = (1, 2, 3, 4, 6, 12), 12, 5, 20


def candidates(chains, step):
    L = len(chains)
    breaks = {i for i in range(1, L) if chains[i] != chains[i - 1]}
    return sorted(set(range(0, L, step)) | breaks | {L}), breaks


def cost_matrix(cand, breaks, fn):
    M = len(cand); cost = np.full((M, M), np.inf)
    for a in range(M - 1):
        for b in range(a + 1, M):
            s, e = cand[a], cand[b]
            if any(s < br < e for br in breaks):
                break
            cost[a, b] = fn(s, e)
    return cost


def dp_all(cost, kmax):
    """dp[k, b] = best cost of covering cand[0:b] with exactly k segments."""
    M = len(cost); dp = np.full((kmax + 1, M), np.inf); arg = np.zeros((kmax + 1, M), int); dp[0, 0] = 0.0
    for k in range(1, kmax + 1):
        for b in range(1, M):
            v = dp[k - 1, :b] + cost[:b, b]
            j = int(np.argmin(v)); dp[k, b], arg[k, b] = v[j], j
    return dp, arg


def labels_from(dp, arg, cand, k, L):
    """labels for the best partition with at most k segments."""
    kb = int(np.argmin(dp[1:k + 1, -1])) + 1
    lab = np.zeros(L, int); b = len(cand) - 1
    for kk in range(kb, 0, -1):
        a = arg[kk, b]; lab[cand[a]:cand[b]] = kk; b = a
    return lab


def rigid_basis(x):
    """orthonormal basis of infinitesimal rigid motions of points x [n,3] -> [3n, <=6]."""
    n = len(x); c = x - x.mean(0); B = np.zeros((3 * n, 6))
    for d in range(3):
        B[d::3, d] = 1.0
    B[1::3, 3], B[2::3, 3] = -c[:, 2], c[:, 1]
    B[0::3, 4], B[2::3, 4] = c[:, 2], -c[:, 0]
    B[0::3, 5], B[1::3, 5] = -c[:, 1], c[:, 0]
    if n < 3:
        B = B[:, :3]
    q, r = np.linalg.qr(B)
    keep = np.abs(np.diag(r)) > 1e-8
    return q[:, keep]


if __name__ == "__main__":
    pdb_dir, pilot_csv, out = sys.argv[1:4]
    rows = [r for r in csv.DictReader(open(pilot_csv)) if r["status"] == "ok"]
    res = []
    for r in rows:
        c, side = r["case"], r["side"]
        sb, cab, chb = load_chain(f"{pdb_dir}/{c}_{side}_b.pdb")
        su, cau, _ = load_chain(f"{pdb_dir}/{c}_{side}_u.pdb")
        ib, iu = [], []
        for a, b, n in difflib.SequenceMatcher(None, sb, su, autojunk=False).get_matching_blocks():
            ib += range(a, a + n); iu += range(b, b + n)
        ib, iu = np.array(ib), np.array(iu)
        holo = cab[ib]; apo = kabsch(cau[iu], holo); ch = chb[ib]; L = len(holo)
        d2 = ((apo - holo) ** 2).sum(1); tot = float(d2.sum())
        cand, breaks = candidates(ch, STEP)
        o = dict(case=c, side=side, n=L, n_chains=len(set(ch)), rmsd=np.sqrt(tot / L))
        # locality: share of squared displacement carried by the 10% most displaced residues; rmsd of the other 90%
        srt = np.sort(d2)[::-1]; top = max(1, int(round(0.1 * L)))
        o["top10_share"] = float(srt[:top].sum() / tot); o["rmsd_wo_top10"] = float(np.sqrt(srt[top:].mean()))
        # (A) oracle cuts for several K
        co = cost_matrix(cand, breaks, lambda s, e: seg_sse(holo[s:e], apo[s:e]))
        dpo, argo = dp_all(co, K)
        for k in KS:
            lab = labels_from(dpo, argo, cand, k, L)
            o[f"oracle{k}"] = np.sqrt(residual(holo, apo, lab) / L)
            o[f"equal{k}"] = np.sqrt(residual(holo, apo, equal_blocks(ch, max(k, len(set(ch))))) / L)
        # (B) cuts predicted from holo ANM only
        try:
            w, v = np.linalg.eigh(hessian(holo))
            lam, U = w[6:6 + NMODE], v[:, 6:6 + NMODE]
            if lam[0] < 1e-6:
                raise ValueError("extra zero mode")
            UW = U / np.sqrt(lam)                       # mode displacements scaled by thermal amplitude

            def anm_cost(s, e):
                seg = UW[3 * s:3 * e]
                q = rigid_basis(holo[s:e])
                return float((seg ** 2).sum() - ((q.T @ seg) ** 2).sum())

            ca = cost_matrix(cand, breaks, anm_cost)
            dpa, arga = dp_all(ca, K)
            lab = labels_from(dpa, arga, cand, K, L)
            o["anm_pred12"] = np.sqrt(residual(holo, apo, lab) / L)
            o["anm_nseg"] = len(np.unique(lab))
        except Exception as ex:
            o["anm_pred12"] = np.nan; o["anm_nseg"] = 0
        res.append(o); print(c, side, L, f"{o['rmsd']:.2f}", f"{o['equal12']:.2f} {o['anm_pred12']:.2f} {o['oracle12']:.2f}", flush=True)
    with open(out, "w", newline="") as f:
        wri = csv.DictWriter(f, res[0].keys()); wri.writeheader(); wri.writerows(res)
