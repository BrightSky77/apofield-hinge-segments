"""Hinge boundaries from holo vs AlphaFold DB (AFDB) comparison, on DB5.5 non-antibody chains.

For each chain, AFDB models are matched to the holo residues by sequence (per TER-separated segment, best-matching
model of that side). Residues with pLDDT < PLDDT_MIN or without a match are ignored in the cost.
'afdb' boundaries = DP over contiguous segments that minimise the per-segment rigid-fit residual of holo -> AFDB
(the same DP as the oracle, with AFDB in place of the true apo). Evaluated against the true apo.
usage: afdb_hinge.py BM5_HADDOCK_READY_DIR AFDB_OUT_DIR BM5_RESULTS_CSV OUT_CSV
"""
import sys, os, csv, difflib, gzip
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import kabsch
from pilot_partition import residual
from pilot_hinge import candidates, cost_matrix, dp_all, labels_from
from bm5_hinge import load as load_bm5

ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
       "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
PLDDT_MIN, K, STEP = 70.0, 12, 5


def load_af(path):
    seq, ca, pl = [], [], []
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":            # some downloads arrive gzip-compressed
        raw = gzip.decompress(raw)
    for l in raw.decode(errors="replace").splitlines():
        if l.startswith("ATOM") and l[12:16].strip() == "CA" and l[17:20] in ONE:
            seq.append(ONE[l[17:20]]); ca.append([float(l[30:38]), float(l[38:46]), float(l[46:54])]); pl.append(float(l[60:66]))
    return "".join(seq), np.array(ca), np.array(pl)


def map_af(hseq, segs, models):
    """For each TER segment of the holo chain, pick the AF model aligning best; return AF coords (nan where absent)."""
    af = np.full((len(hseq), 3), np.nan)
    for sid in np.unique(segs):
        idx = np.where(segs == sid)[0]; sub = "".join(hseq[i] for i in idx)
        best = None
        for seq, ca, pl in models:
            sm = difflib.SequenceMatcher(None, sub, seq, autojunk=False)
            hits = sum(b.size for b in sm.get_matching_blocks())
            if best is None or hits > best[0]:
                best = (hits, sm, ca, pl)
        if best is None or best[0] < 0.5 * len(idx):
            continue
        _, sm, ca, pl = best
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                if pl[b + k] >= PLDDT_MIN:
                    af[idx[a + k]] = ca[b + k]
    return af


def masked_sse(h, a):
    m = ~np.isnan(a[:, 0])
    if m.sum() < 3:
        return 0.0
    return float(((kabsch(h[m], a[m]) - a[m]) ** 2).sum())


if __name__ == "__main__":
    root, afdir, bm5_csv, out_csv = sys.argv[1:5]
    prev = {(r["case"], r["side"]): r for r in csv.DictReader(open(bm5_csv)) if r["status"] == "ok"}
    amap = {}
    for r in csv.DictReader(open(f"{afdir}/mapping.csv")):
        amap.setdefault((r["case"], r["side"]), []).append(r)
    out = []
    for (case, side), rows in sorted(amap.items()):
        if (case, side) not in prev or not all(r["af_file"] for r in rows):
            continue
        base = f"{root}/{case}/{case}_{side}"
        rb, ru = load_bm5(base + "_b-matched.pdb"), load_bm5(base + "_u.pdb")
        keys = [k for k in rb if k in ru]
        holo = np.array([rb[k][0] for k in keys]); apo = kabsch(np.array([ru[k][0] for k in keys]), holo)
        segs = np.array([rb[k][1] for k in keys]); hseq = [ONE[k[2]] for k in keys]
        models = [load_af(f"{afdir}/structures/{f}") for f in sorted({r["af_file"] for r in rows})]
        af = map_af(hseq, segs, models)
        m = ~np.isnan(af[:, 0]); cov = float(m.mean())
        rec = dict(case=case, side=side, n=len(holo), coverage=cov)
        if m.sum() < 30:
            out.append(dict(rec, status="low_coverage")); continue
        afal = kabsch(af[m], holo[m])
        rec["af_holo_rmsd"] = float(np.sqrt(((afal - holo[m]) ** 2).sum(1).mean()))
        rec["af_apo_rmsd"] = float(np.sqrt(((kabsch(af[m], apo[m]) - apo[m]) ** 2).sum(1).mean()))
        cand, breaks = candidates(segs, STEP)
        cost = cost_matrix(cand, breaks, lambda s, e: masked_sse(holo[s:e], af[s:e]))
        dp, arg = dp_all(cost, K)
        lab = labels_from(dp, arg, cand, K, len(holo))
        rec["afdb_K12"] = float(np.sqrt(residual(holo, apo, lab) / len(holo)))
        for k in ("rmsd", "equal_K12", "anm_K12_c13_m20", "oracle_K12"):
            rec[k] = float(prev[(case, side)][k])
        out.append(dict(rec, status="ok"))
        print(case, side, len(holo), f"cov {cov:.2f} rmsd {rec['rmsd']:.2f} eq {rec['equal_K12']:.2f} "
              f"anm {rec['anm_K12_c13_m20']:.2f} afdb {rec['afdb_K12']:.2f} or {rec['oracle_K12']:.2f}", flush=True)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
