"""Robustness run on the antibody-antigen set (same 125 bodies as the preliminary test):
K in (6, 12, 24) and ANM settings (cutoff 10/13/16 A, 10/20/40 modes).
usage: ab_hinge_robust.py PDB_DIR PILOT_CSV OUT_CSV [NPROC]
"""
import sys, os, csv, difflib
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_decoders import kabsch
from pilot_partition import load_chain
from hinge_core import run_chain
from bm5_hinge import KS, CONFIGS


def job(args):
    pdb_dir, case, side = args
    rec = dict(case=case, side=side)
    try:
        sb, cab, chb = load_chain(f"{pdb_dir}/{case}_{side}_b.pdb")
        su, cau, _ = load_chain(f"{pdb_dir}/{case}_{side}_u.pdb")
        ib, iu = [], []
        for a, b, n in difflib.SequenceMatcher(None, sb, su, autojunk=False).get_matching_blocks():
            ib += range(a, a + n); iu += range(b, b + n)
        ib, iu = np.array(ib), np.array(iu)
        holo = cab[ib]; apo = kabsch(cau[iu], holo)
        return dict(rec, status="ok", **run_chain(holo, apo, chb[ib], Ks=KS, anm_configs=CONFIGS))
    except Exception as ex:
        return dict(rec, status=f"error:{type(ex).__name__}")


if __name__ == "__main__":
    pdb_dir, pilot_csv, out_csv = sys.argv[1:4]
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
    rows = [r for r in csv.DictReader(open(pilot_csv)) if r["status"] == "ok"]
    with Pool(nproc) as p:
        res = list(p.imap_unordered(job, [(pdb_dir, r["case"], r["side"]) for r in rows]))
    keys = []
    for r in res:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(res)
    print(len(res), sum(r["status"] == "ok" for r in res))
