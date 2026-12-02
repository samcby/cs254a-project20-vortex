"""Check both models and rebuild per-stage and whole-chain metrics."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "spatial_gemm/results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    lines = path.read_text().splitlines()
    require(lines and lines[-1] == "PASSED!", path)
    def parse(line):
        return {k: int(v) if v.isdecimal() else v for k, v in
                (item.split("=") for item in line.split()[1:])}
    verify, = [parse(line) for line in lines if line.startswith("VERIFY ")]
    return [parse(line) for line in lines if line.startswith("STAGE ")], verify


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    stock, obs = root / "stock", root / "observed"
    cfg = (obs / "effective.txt").read_text().split()
    require(cfg == (stock / "effective.txt").read_text().split() ==
            (PREVIOUS / "effective-gemm.txt").read_text().split(), "Hardware mismatch")
    require((stock / "kernel.sha256").read_text() == (obs / "kernel.sha256").read_text(), "Binary mismatch")
    for key, v in dict(NUM_CORES=2, NUM_CLUSTERS=1, SOCKET_SIZE=1, NUM_DXA_CORES=1,
                       NUM_TCU_BLOCKS=4, MEM_BLOCK_SIZE=64, L2_ENABLED=1, L2_WRITEBACK=1,
                       DCACHE_ENABLED=0, EXT_DXA_ENABLED=1, TCU_WGMMA_ENABLED=1).items():
        require(f"-DVX_CFG_{key}={v}" in cfg, key)
    stages, chains = [], []
    with (PREVIOUS / "measurements.csv").open() as f:
        hashes = {(int(r["K"]), int(r["seed"])):int(r["output_hash"]) for r in csv.DictReader(f)}
    for k in (64, 256):
        for seed in (1, 2026):
            for mode in ("separate", "fused", "intra", "split"):
                name = f"{mode}_k{k}_s{seed}.log"
                original, original_check = records(stock / name)
                measured, check = records(obs / name)
                require(original_check == check and check["hash"] == hashes[k,seed], name)
                require((check["mode"],check["K"],check["seed"]) == (mode,k,seed), name)
                require(all(v == 0 for key,v in check.items() if key.endswith("errors")), name)
                require((check["core0"],check["core1"]) == (0,1), name)
                require(check["tiles0"] == check["tiles1"] == (16 if mode == "split" else 8), name)
                order = ["pack_inputs","gemm_raw","relu_only"] if mode == "separate" else [mode]
                require([r["name"] for r in measured] == [r["name"] for r in original] == order, name)
                group = []
                for r,s in zip(measured, original):
                    require(all(r[key] == val for key,val in s.items()), f"Observer changed stage {name}")
                    active = r["name"] not in ("pack_inputs","relu_only")
                    require(r["transfers"] == (2 * 16 * (k//16) if active else 0), name)
                    require(r["useful0"] + r["useful1"] == (128*k if active else 0), name)
                    require(0 <= r["worker_cycles"] <= 2*r["cycles"], name)
                    require(0 <= r["write_bytes"] <= 64*r["writes"], name)
                    require(r["useful1"] == (0 if mode=="split" else r["useful0"]), name)
                    totals = dict(cycles=r["cycles"], read_requests=r["reads"], write_requests=r["writes"],
                                  dram_read_bytes=64*r["reads"], dram_enabled_write_bytes=r["write_bytes"],
                                  dram_block_bytes=64*(r["reads"]+r["writes"]), transfers=r["transfers"],
                                  dxa_worker_cycles=r["worker_cycles"], tcu_slots0=r["useful0"], tcu_slots1=r["useful1"])
                    group.append(totals)
                    stages.append(dict(K=k, seed=seed, mode=mode, stage=r["name"], **totals))
                total = {key:sum(r[key] for r in group) for key in group[0]}
                t = total["cycles"]
                chains.append(dict(K=k, seed=seed, mode=mode, launches=len(order), **total,
                    dxa_occupancy_pct=round(100*total["dxa_worker_cycles"]/(2*t),4),
                    tcu_compute_issue_pct=round(100*(total["tcu_slots0"]+total["tcu_slots1"])/(8*t),4),
                    output_hash=check["hash"]))
    save(root/"stages.csv", stages)
    save(root/"chains.csv", chains)
    for r in chains:
        if r["seed"]==1:
            print(*(r[key] for key in ("K","mode","cycles","dram_read_bytes","dram_enabled_write_bytes",
                                       "dram_block_bytes","dxa_occupancy_pct","tcu_compute_issue_pct")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
