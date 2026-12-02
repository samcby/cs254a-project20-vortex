"""Verify RTL slot lifetimes and locate each tile's final output stores on the launch timeline."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batched_publish.slot_reuse import DATA_OFFSET, TILE_BYTES, fields
from batched_publish.analyze import queue_handoffs
from gemm_trace.core_overlap import write_rows


def one_line(lines, prefix):
    line, = [s for s in lines if s.startswith(prefix)]
    return line


def global_index(tile, local):
    row, col = divmod(local, 32)
    return (tile//4*64+row)*128 + tile%4*32+col


def analyze(out, mode, ops, raw, expected, *, paired=None):
    lines = (out/f"rtl_{mode}.log").read_text().splitlines()
    begin = int(one_line(lines, "RUN_BEGIN ").split()[1])
    end = int(one_line(lines, "RUN_END ").split()[1])
    addrs = fields(one_line(lines, "ADDR "))
    y, queue = (int(addrs[k], 0) for k in ("y", "queue"))
    data = queue + DATA_OFFSET
    assert data+2*TILE_BYTES <= y or y+4*len(expected) <= queue
    atoms = [{k: int(v, 0) for k,v in fields(line).items()} for line in lines if line.startswith("L2_AMO ")]
    pp = mode == "pp" if paired is None else paired
    if pp:
        handoffs = queue_handoffs(atoms, begin, end, mode, 8)
        assert min(e["addr"] for e in atoms) == queue
    else:
        assert not atoms
    outputs = [[] for _ in range(8)]
    stores, loads = [[], []], [[], []]
    with gzip.open(out/f"core_{mode}.log.gz", "rt") as trace:
        for line in trace:
            if not line.startswith("CORE event=lsu "):
                continue
            e = fields(line)
            addr = int(e["addr"], 16)
            core, tick = int(e["core"]), int(e["cycle"])-begin
            if y <= addr < y+4*len(expected):
                assert addr % 4 == 0 and 0 <= tick < end-begin
                assert ops[e["pc"]] in ("fsw","sw")
                index = (addr-y)//4
                row, col = divmod(index,128)
                tile = row//64*4+col//32
                assert core == (1 if pp else tile%2)
                assert expected[index] == int(e["rhs"]), (mode, tile, tick, index)
                outputs[tile].append((tick, core, row%64*32+col%32))
            elif data <= addr < data+2*TILE_BYTES:
                assert pp and addr % 4 == 0 and 0 <= tick < end-begin
                slot, offset = divmod(addr-data, TILE_BYTES)
                if core == 0:
                    assert ops[e["pc"]] in ("sw","fsw")
                    stores[slot].append((tick, offset//4, int(e["rhs"])))
                else:
                    assert ops[e["pc"]] in ("lw","flw")
                    loads[slot].append((tick, offset//4))

    writer_offsets = {r*32+c for r in range(0,64,8) for c in range(0,32,4)}
    reader_offsets = set(range(0,2048,32))
    rows = []
    for tile, events in enumerate(outputs):
        assert len(events) == 64
        assert {i for _,_,i in events} == (reader_offsets if pp else writer_offsets)
        row = dict(mapping=mode, tile=tile, core=events[0][1], sampled_output_stores=len(events),
                   first_output_store=events[0][0], last_output_store=events[-1][0],
                   first_slot_write="", last_slot_write="", ready="", first_slot_load="", last_slot_load="", ack="")
        if pp:
            s, generation = tile % 2, tile//2
            assert len(stores[s]) == len(loads[s]) == 4*64
            writes = stores[s][generation*64:(generation+1)*64]
            reads = loads[s][generation*64:(generation+1)*64]
            assert {i for _,i,_ in writes} == writer_offsets and {i for _,i in reads} == reader_offsets
            assert all(raw[global_index(tile,i)] == value for _,i,value in writes)
            h = handoffs[tile]
            assert writes[-1][0] < h["ready_publish"] < h["ready_read"] < reads[0][0]
            assert reads[-1][0] < events[-1][0] < h["ack_publish"]
            if tile >= 2:
                assert handoffs[tile-2]["ack_read_before_reuse"] < writes[0][0]
            row.update(first_slot_write=writes[0][0], last_slot_write=writes[-1][0],
                       ready=h["ready_publish"], first_slot_load=reads[0][0], last_slot_load=reads[-1][0],
                       ack=h["ack_publish"])
        rows.append(row)
    if pp:
        for a, b in zip(rows[::2], rows[1::2]):
            assert b["last_slot_write"] < a["ready"] < b["ready"]
            assert b["last_output_store"] < a["ack"] < b["ack"]
    return rows


def main(out):
    from reference import reference_bits
    raw, expected = reference_bits()
    assert len(raw) == len(expected) == 128*128
    with (out/"core_instructions.csv").open(newline="") as stream:
        ops = {r["pc"]:r["mnemonic"] for r in csv.DictReader(stream)}
    rows = []
    for mode in ("fused", "pp"):
        tiles = analyze(out, mode, ops, raw, expected)
        rows.extend(tiles)
        print(mode, "tile last output-store cycles:", [r["last_output_store"] for r in tiles])
    write_rows(out/"tile_progress.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE/"results")
    main(parser.parse_args().out)
