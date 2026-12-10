"""Hinge-boundary experiment on Docking Benchmark 5.5 (BM5-clean), non-antibody complexes.

Bound (b-matched) and unbound (u) files share residues and numbering. Each partner (receptor r, ligand l)
is one chain; TER records separate merged chains, which are treated as separate chains (no segment spans them).
usage: bm5_hinge.py BM5_HADDOCK_READY_DIR OUT_CSV [MAX_LEN] [NPROC]
"""
import sys, os, csv
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import kabsch
from hinge_core import run_chain

STD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
       "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
KS = (6, 12, 24)
CONFIGS = ((13.0, 20), (10.0, 20), (16.0, 20), (13.0, 10), (13.0, 40))


def load(path):
    """Ca coordinates keyed by (chain, residue number, residue name); a segment id that increments at every TER."""
    rows, seg = {}, 0
    for l in open(path):
        if l.startswith("TER"):
            seg += 1
        elif l.startswith("ATOM") and l[12:16].strip() == "CA" and l[17:20] in STD and l[16] in " A":
            key = (l[21], l[22:27].strip(), l[17:20])
            if key not in rows:
                rows[key] = ([float(l[30:38]), float(l[38:46]), float(l[46:54])], seg)
    return rows


def job(args):
    root, case, side, max_len = args
    base = f"{root}/{case}/{case}_{side}"
    rec = dict(case=case, side=side)
    try:
        rb, ru = load(base + "_b-matched.pdb"), load(base + "_u.pdb")
        keys = [k for k in rb if k in ru]                 # bound file order, residues present in both
        if len(keys) < 0.9 * len(rb):
            return dict(rec, status="mismatch", n=len(rb))
        hb = np.array([rb[k][0] for k in keys]); hu = np.array([ru[k][0] for k in keys])
        chb = np.array([rb[k][1] for k in keys])
        if len(hb) < 30:
            return dict(rec, status="too_short", n=len(hb))
        if len(hb) > max_len:
            return dict(rec, status="too_long", n=len(hb))
        apo = kabsch(hu, hb)
        out = run_chain(hb, apo, chb, Ks=KS, anm_configs=CONFIGS)
        return dict(rec, status="ok", **out)
    except Exception as ex:
        return dict(rec, status=f"error:{type(ex).__name__}")


if __name__ == "__main__":
    root, out_csv = sys.argv[1], sys.argv[2]
    max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
    cases = [l.strip() for l in open(f"{root}/categories/non-antibody.txt") if l.strip()]
    cat = {}
    for f in os.listdir(f"{root}/categories"):
        if f.endswith(".txt") and len(f) == 6:
            for l in open(f"{root}/categories/{f}"):
                cat[l.strip()] = f[:2]
    jobs = [(root, c, s, max_len) for c in cases for s in ("r", "l")]
    with Pool(nproc) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            r["category"] = cat.get(r["case"], "")
            res.append(r)
            if r.get("status") == "ok":
                print(i, r["case"], r["side"], r["n"], f"{r['rmsd']:.2f}",
                      f"eq {r['equal_K12']:.2f} anm {r['anm_K12_c13_m20']:.2f} or {r['oracle_K12']:.2f}", flush=True)
            else:
                print(i, r["case"], r["side"], r.get("status"), flush=True)
    keys = []
    for r in res:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(res)
