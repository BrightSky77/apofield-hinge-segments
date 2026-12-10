"""Download AlphaFold DB models for the Docking Benchmark 5.5 non-antibody chains.

Needs internet access and Python 3 only (standard library, no installs).

    python fetch_afdb.py afdb_targets.csv afdb_out

Steps
  1. For each PDB entry in afdb_targets.csv, ask PDBe (SIFTS) which UniProt protein each chain is.
  2. For each UniProt accession, ask AlphaFold DB for its model and download the PDB file.
  3. Write afdb_out/mapping.csv (one row per PDB chain) and afdb_out/log.txt.

Re-running skips files that are already downloaded. When it finishes, zip the afdb_out folder and send it back.
"""
import csv, json, os, sys, time, urllib.request, urllib.error

SIFTS = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{}"
AFDB = "https://alphafold.ebi.ac.uk/api/prediction/{}"


def get(url, tries=4, binary=False):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
                return data if binary else json.loads(data.decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # network hiccup
            err = e
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed {url}: {err}")


def main(targets_csv, out_dir):
    os.makedirs(f"{out_dir}/structures", exist_ok=True)
    log = open(f"{out_dir}/log.txt", "a")
    rows = list(csv.DictReader(open(targets_csv)))
    pdb_ids = sorted({r["pdb"].lower() for r in rows})

    # 1. PDB chain -> UniProt accession(s)
    chain_map = {}  # (pdb, chain) -> list of (accession, unp_start, unp_end)
    for n, pid in enumerate(pdb_ids, 1):
        try:
            js = get(SIFTS.format(pid)) or {}
        except RuntimeError as e:
            print(e, file=log); continue
        for acc, info in js.get(pid, {}).get("UniProt", {}).items():
            for m in info.get("mappings", []):
                chain_map.setdefault((pid, m["chain_id"]), []).append(
                    (acc, m.get("unp_start"), m.get("unp_end")))
        print(f"[SIFTS {n}/{len(pdb_ids)}] {pid}", flush=True)
        time.sleep(0.2)

    # 2. UniProt -> AlphaFold DB model
    accs = sorted({a for v in chain_map.values() for a, _, _ in v})
    af_file = {}
    for n, acc in enumerate(accs, 1):
        dest = f"{out_dir}/structures/AF-{acc}.pdb"
        if os.path.exists(dest):
            af_file[acc] = os.path.basename(dest); continue
        try:
            entries = get(AFDB.format(acc))
            if not entries:
                print(f"no AFDB model for {acc}", file=log); continue
            url = entries[0]["pdbUrl"]
            open(dest, "wb").write(get(url, binary=True))
            af_file[acc] = os.path.basename(dest)
            print(f"[AFDB {n}/{len(accs)}] {acc}", flush=True)
        except Exception as e:
            print(f"{acc}: {e}", file=log)
        time.sleep(0.2)

    # 3. mapping table
    with open(f"{out_dir}/mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "side", "pdb", "chain", "uniprot", "unp_start", "unp_end", "af_file"])
        for r in rows:
            pid = r["pdb"].lower()
            for ch in r["chains"]:
                hits = chain_map.get((pid, ch)) or [("", "", "")]
                for acc, s, e in hits:
                    w.writerow([r["case"], r["side"], pid, ch, acc, s, e, af_file.get(acc, "")])
    got = sum(1 for a in accs if a in af_file)
    print(f"done: {len(chain_map)} chains mapped, {got}/{len(accs)} AlphaFold models downloaded. See {out_dir}/log.txt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "afdb_out")
