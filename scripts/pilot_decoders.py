"""Pilot: how much of the real bound->unbound displacement do three holo-derived low-dimensional
representations capture at matched degrees of freedom (DOF)?  Bases come from the bound structure only;
coefficients are fitted with the true unbound structure (so these are upper bounds, not predictions).
  modes    : K lowest ANM modes of the isolated bound body                       (DOF = K)
  iface    : top-K response directions for forces on interface residues (G S)    (DOF = K)
  randsite : same, forces on the same number of random non-interface residues    (DOF = K)
  rigid    : K/6 spatial segments (k-means on bound CA), one rigid motion each    (DOF = K)
Also H1: fit interface forces to the interface displacement only, predict the rest.
usage: pilot_decoders.py PDB_DIR OUT_CSV ANM_CUTOFF [exclude ids...]
"""
import sys, os, csv, difflib
import numpy as np
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2

ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
           MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", MSE="M")
DOFS = (12, 24, 72)


def load(path):
    """-> seq (str), ca [L,3], list of heavy-atom arrays per residue. First altloc only, residues with CA only."""
    res = {}; order = []
    for l in open(path):
        if not l.startswith(("ATOM", "HETATM")) or l[17:20] not in ONE or l[16] not in " A" or l[76:78].strip() == "H":
            continue
        key = (l[21], l[22:27])
        if key not in res:
            res[key] = dict(name=l[17:20], ca=None, xyz=[]); order.append(key)
        p = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        res[key]["xyz"].append(p)
        if l[12:16].strip() == "CA":
            res[key]["ca"] = p
    keep = [k for k in order if res[k]["ca"] is not None]
    return ("".join(ONE[res[k]["name"]] for k in keep), np.array([res[k]["ca"] for k in keep]),
            [np.array(res[k]["xyz"]) for k in keep])


def kabsch(P, Q):
    """P moved onto Q."""
    pm, qm = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pm).T @ (Q - qm))
    d = np.sign(np.linalg.det(U @ Vt))
    return (P - pm) @ (U @ np.diag([1, 1, d]) @ Vt) + qm


CUTOFF = 13.0


def hessian(ca, cutoff=None):
    cutoff = cutoff or CUTOFF
    L = len(ca); d = ca[:, None] - ca[None]; r2 = (d ** 2).sum(-1)
    w = ((r2 < cutoff ** 2) & ~np.eye(L, dtype=bool)).astype(float)
    blk = -(w / np.where(r2 > 0, r2, 1.0))[..., None, None] * d[..., :, None] * d[..., None, :]
    i = np.arange(L); blk[i, i] = -blk.sum(1)
    return blk.transpose(0, 2, 1, 3).reshape(3 * L, 3 * L)


def cols(sites):
    return (3 * np.asarray(sites)[:, None] + np.arange(3)).reshape(-1)


def captured(basis, delta):
    """fraction of squared displacement inside span(basis) (orthonormal columns)."""
    return float(((basis.T @ delta) ** 2).sum() / (delta ** 2).sum())


def rigid_fit(holo, apo, labels):
    out = holo.copy()
    for s in np.unique(labels):
        m = labels == s
        out[m] = kabsch(holo[m], apo[m]) if m.sum() >= 4 else holo[m] + (apo[m] - holo[m]).mean(0)
    return out


def analyse(pdb_dir, case, side, rng):
    other = "l" if side == "r" else "r"
    sb, cab, xb = load(f"{pdb_dir}/{case}_{side}_b.pdb")
    su, cau, _ = load(f"{pdb_dir}/{case}_{side}_u.pdb")
    _, _, xo = load(f"{pdb_dir}/{case}_{other}_b.pdb")
    ib, iu = [], []
    for a, b, n in difflib.SequenceMatcher(None, sb, su, autojunk=False).get_matching_blocks():
        ib += range(a, a + n); iu += range(b, b + n)
    ib, iu = np.array(ib), np.array(iu)
    cov = len(ib) / max(len(sb), 1)
    if len(ib) < 50 or cov < 0.85 or len(ib) > 900:
        return dict(case=case, side=side, n=len(ib), cov=round(cov, 2), status="skipped")
    holo = cab[ib]; apo = kabsch(cau[iu], holo); L = len(holo)
    delta = (apo - holo).reshape(-1); rmsd = float(np.sqrt((delta ** 2).sum() / L))
    tree = cKDTree(np.concatenate(xo))
    iface_all = np.array([len(tree.query_ball_point(x, 5.0, return_length=False)) and
                          any(len(h) for h in tree.query_ball_point(x, 5.0)) for x in xb], dtype=bool)
    iface = np.where(iface_all[ib])[0]; rest = np.setdiff1d(np.arange(L), iface)
    rec = dict(case=case, side=side, n=L, cov=round(cov, 2), status="ok", rmsd=rmsd, n_iface=len(iface),
               iface_share=float((delta.reshape(L, 3)[iface] ** 2).sum() / (delta ** 2).sum()) if len(iface) else np.nan)
    if len(iface) < 8:
        rec["status"] = "few_iface"; return rec
    val, vec = np.linalg.eigh(hessian(holo)); val, vec = val[6:], vec[:, 6:]
    G = (vec / val) @ vec.T
    Ui = np.linalg.svd(G[:, cols(iface)], full_matrices=False)[0]
    rs = rng.choice(rest, size=len(iface), replace=False) if len(rest) >= len(iface) else rest
    Ur = np.linalg.svd(G[:, cols(rs)], full_matrices=False)[0]
    for K in DOFS:
        rec[f"chance{K}"] = K / (3 * L - 6)
        rec[f"modes{K}"] = captured(vec[:, :K], delta)
        rec[f"iface{K}"] = captured(Ui[:, :K], delta) if Ui.shape[1] >= K else np.nan
        rec[f"randsite{K}"] = captured(Ur[:, :K], delta) if Ur.shape[1] >= K else np.nan
        _, lab = kmeans2(holo, K // 6, minit="++", seed=0)
        res = rigid_fit(holo, apo, lab) - apo
        rec[f"rigid{K}"] = 1.0 - float((res ** 2).sum() / (delta ** 2).sum())
    # per-body matched DOF: the whole interface-force subspace vs the same number of lowest modes
    k_full = Ui.shape[1]
    rec["dof_full"] = k_full; rec["iface_full"] = captured(Ui, delta); rec["modes_full"] = captured(vec[:, :k_full], delta)
    rec["randsite_full"] = captured(Ur, delta) if Ur.shape[1] == k_full else np.nan
    # H1: forces fitted on interface displacement only -> predict the rest
    d3 = delta.reshape(L, 3)
    # null: the rest moves as ONE rigid body that cancels the interface's net translation/rotation
    # (what global superposition alone implies; uses interface displacement only, no elastic model)
    xc = holo - holo.mean(0)
    def skew(v):
        return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    A6 = np.zeros((6, 6)); b6 = np.zeros(6)
    for i in rest:                       # d_i = a + w x x_i ; sum d = 0 and sum x cross d = 0 over all residues
        Si = skew(xc[i])
        A6[:3, :3] += np.eye(3); A6[:3, 3:] += -Si; A6[3:, :3] += Si; A6[3:, 3:] += -Si @ Si
    b6[:3] = -d3[iface].sum(0); b6[3:] = -np.cross(xc[iface], d3[iface]).sum(0)
    aw = np.linalg.lstsq(A6, b6, rcond=None)[0]
    pred0 = aw[:3] + np.cross(aw[3:], xc[rest])
    rec["h1_r_eckart"] = float(np.corrcoef(pred0.ravel(), d3[rest].ravel())[0, 1])
    rec["h1_gain_eckart"] = 1.0 - float(((pred0 - d3[rest]) ** 2).sum() / (d3[rest] ** 2).sum())
    def held_out(sites):
        A = G[np.ix_(cols(iface), cols(sites))]
        lam = 1e-2 * np.trace(A.T @ A) / A.shape[1]
        f = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ d3[iface].reshape(-1))
        pred = (G[:, cols(sites)] @ f).reshape(L, 3)
        r = np.corrcoef(pred[rest].ravel(), d3[rest].ravel())[0, 1]
        gain = 1.0 - float(((pred[rest] - d3[rest]) ** 2).sum() / (d3[rest] ** 2).sum())
        return float(r), gain
    rec["h1_r"], rec["h1_gain"] = held_out(iface)
    rec["h1_r_rand"], rec["h1_gain_rand"] = held_out(rs)
    return rec


if __name__ == "__main__":
    pdb_dir, out = sys.argv[1], sys.argv[2]; CUTOFF = float(sys.argv[3]); excl = {x.upper() for x in sys.argv[4:]}
    cases = sorted({f[:4] for f in os.listdir(pdb_dir) if f.endswith("_r_b.pdb")} - excl)
    rng = np.random.default_rng(0); rows = []
    for c in cases:
        for side in "rl":
            try:
                rows.append(analyse(pdb_dir, c, side, rng))
            except Exception as e:
                rows.append(dict(case=c, side=side, status=f"error {type(e).__name__}: {e}"[:80]))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "side", "status", "n", "cov", "rmsd", "n_iface"), k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r["status"] for r in rows))
