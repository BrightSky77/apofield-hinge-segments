"""Same 125 antibody-antigen bodies: how much of the bound->unbound displacement can K rigid segments capture
when segments are (a) spatial k-means on holo CA, (b) equal sequence-contiguous blocks (ApoField-like init),
(c) best sequence-contiguous blocks (dynamic programming, uses the true apo -> oracle, boundaries every STEP residues).
Chain breaks are always allowed as boundaries; contiguous segments never cross chains.
usage: pilot_partition.py PDB_DIR PILOT_CSV OUT_CSV
"""
import sys, os, csv, difflib
import numpy as np
from scipy.cluster.vq import kmeans2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import ONE, kabsch

K, STEP = 12, 5


def load_chain(path):
    res = {}; order = []
    for l in open(path):
        if not l.startswith(("ATOM", "HETATM")) or l[17:20] not in ONE or l[16] not in " A":
            continue
        key = (l[21], l[22:27])
        if key not in res:
            res[key] = dict(name=l[17:20], ca=None); order.append(key)
        if l[12:16].strip() == "CA":
            res[key]["ca"] = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
    keep = [k for k in order if res[k]["ca"] is not None]
    return "".join(ONE[res[k]["name"]] for k in keep), np.array([res[k]["ca"] for k in keep]), np.array([k[0] for k in keep])


def seg_sse(h, a):
    if len(h) < 3:
        return float(((h - a - (h - a).mean(0)) ** 2).sum())
    return float(((kabsch(h, a) - a) ** 2).sum())


def residual(holo, apo, labels):
    return sum(seg_sse(holo[labels == s], apo[labels == s]) for s in np.unique(labels))


def equal_blocks(chains, K):
    L = len(chains); bounds = [0] + [i for i in range(1, L) if chains[i] != chains[i - 1]] + [L]
    lens = np.diff(bounds); k_ch = np.maximum(1, np.round(K * lens / L).astype(int))
    while k_ch.sum() > K: k_ch[np.argmax(k_ch)] -= 1
    while k_ch.sum() < K: k_ch[np.argmax(lens / k_ch)] += 1
    lab = np.zeros(L, int); nxt = 0
    for (s, e), k in zip(zip(bounds[:-1], bounds[1:]), k_ch):
        cut = np.linspace(s, e, k + 1).round().astype(int)
        for j in range(k):
            lab[cut[j]:cut[j + 1]] = nxt; nxt += 1
    return lab


def best_contiguous(holo, apo, chains, K, step):
    L = len(holo)
    breaks = {i for i in range(1, L) if chains[i] != chains[i - 1]}
    cand = sorted(set(range(0, L, step)) | breaks | {L})
    idx = {c: n for n, c in enumerate(cand)}; M = len(cand)
    cost = np.full((M, M), np.inf)
    for a in range(M - 1):
        for b in range(a + 1, M):
            s, e = cand[a], cand[b]
            if any(s < br < e for br in breaks):
                break
            cost[a, b] = seg_sse(holo[s:e], apo[s:e])
    INF = np.inf; dp = np.full((K + 1, M), INF); arg = np.zeros((K + 1, M), int); dp[0, 0] = 0.0
    for k in range(1, K + 1):
        for b in range(1, M):
            v = dp[k - 1, :b] + cost[:b, b]
            j = int(np.argmin(v)); dp[k, b], arg[k, b] = v[j], j
    k_best = int(np.argmin(dp[1:, M - 1])) + 1      # at most K segments
    lab = np.zeros(L, int); b = M - 1
    for k in range(k_best, 0, -1):
        a = arg[k, b]; lab[cand[a]:cand[b]] = k; b = a
    return lab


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
        tot = float(((apo - holo) ** 2).sum())
        _, km = kmeans2(holo, K, minit="++", seed=0)
        out_r = dict(case=c, side=side, n=L, n_chains=len(set(ch)), rmsd=np.sqrt(tot / L))
        for name, lab in (("spatial", km), ("seq_equal", equal_blocks(ch, K)), ("seq_best", best_contiguous(holo, apo, ch, K, STEP))):
            rs = residual(holo, apo, lab)
            out_r[f"{name}_cap"] = 1 - rs / tot; out_r[f"{name}_rmsd"] = np.sqrt(rs / L)
        res.append(out_r)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, res[0].keys()); w.writeheader(); w.writerows(res)
    from scipy.stats import wilcoxon
    for name, sel in (("all", lambda r: True), (">2A", lambda r: r["rmsd"] > 2), ("1-2A", lambda r: 1 < r["rmsd"] <= 2)):
        s = [r for r in res if sel(r)]
        print(f"== {name} n={len(s)} rmsd med {np.median([r['rmsd'] for r in s]):.2f}")
        for m in ("spatial", "seq_equal", "seq_best"):
            print(f"   {m:9s} captured {np.median([r[m+'_cap'] for r in s]):.2f}  residual RMSD {np.median([r[m+'_rmsd'] for r in s]):.2f}")
        for a, b in (("spatial", "seq_equal"), ("spatial", "seq_best"), ("seq_best", "seq_equal")):
            x = np.array([r[a + "_cap"] - r[b + "_cap"] for r in s])
            print(f"   {a} - {b}: median {np.median(x):+.3f}, {a} better in {100*np.mean(x>0):.0f}%, p={wilcoxon(x).pvalue:.1e}")
    print("chains per body:", sorted({r["n_chains"] for r in res}))
