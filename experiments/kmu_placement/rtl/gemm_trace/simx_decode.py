"""Audit the SimX run window, operand-ready WGMMA events, shared-L2 flags and fences."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure(out, mode):
    host = (out / f'simx_{mode}_observed.log').read_text()
    assert host == (out / f'simx_{mode}_control.log').read_text() and host.endswith('PASSED!\n')
    assert 'M=64 N=128 K=16 seed=1' in host and 'output_hash=8943531074603557669 errors=0 slot_errors=0 flag_errors=0' in host
    held, active, transactions, fences, scans, live, tcu, bounds = {}, {}, [], [], set(), [[], []], [], {}
    for line in (out / f'simx_{mode}_observed.events').read_text().splitlines():
        e = line.split()
        if not e or e[0] not in ('Q', 'G'):
            continue
        kind, cycle = e[1], int(e[2])
        v = list(map(int, e[3:]))
        if kind in ('START','END'):
            assert kind not in bounds
            bounds[kind] = cycle
        elif kind == 'LIVE':
            core, state = v
            live[core].append((cycle,state))
        elif kind == 'TCU':
            core, wid, block, pc, m, n, k = v
            tcu.append((cycle,core,wid,block,pc,m,n,k))
        elif kind == 'FENCE':
            core, block, on, pc = v
            assert block == 0
            if on:
                assert core not in held
                held[core] = (cycle,pc)
            else:
                start, lockpc = held.pop(core)
                assert pc == lockpc and cycle > start
                fences.append(dict(core=core, pc=hex(pc), start=start, end=cycle))
        elif kind == 'SCAN':
            scans.add(cycle)
        elif kind in ('ISSUE','RETURN','COMMIT','ADMIT'):
            if kind in ('ISSUE','RETURN'):
                core, _, pc, addr, op, value = v
            else:
                hart, _, addr, op, *extra = v
                core, thread = divmod(hart, 8 * 32)
                assert thread == 0
            key = core,addr,op
            if kind == 'ISSUE':
                assert key not in active
                active[key] = dict(core=core,addr=addr,op=op,pc=pc,rhs=value,issue=cycle)
            elif kind == 'ADMIT':
                active[key]['admit'] = cycle
            elif kind == 'COMMIT':
                old,rhs,new = extra
                assert rhs == active[key]['rhs'] and new == (rhs if op == 5 else old+rhs)
                active[key].update(commit=cycle,old=old)
            else:
                t = active.pop(key)
                assert value == t['old'] and t['issue'] <= t['admit'] <= t['commit'] <= cycle
                t['returned'] = cycle
                transactions.append(t)
        else:
            raise ValueError(kind)
    assert not held and not active
    lo, hi = bounds['START'], bounds['END']
    locks = [{i for f in fences if f['core'] == c for i in range(f['start'],f['end'])} for c in (0,1)]
    assert all(lo <= i < hi for i in locks[0] | locks[1])
    scanning = {i for i in scans if lo <= i < hi}
    assert all(len(a)==2 and [v for _,v in a]==[1,0] for a in live)
    puts = [(0x800009dc, 'ready'), (0x8000067c,'ack')]
    gets = [(0x800004d4, 'ready'), (0x80000910,'ack')]
    generations = defaultdict(dict)
    if mode == 'split':
        base, = {t['addr'] for t in transactions if t['pc']==puts[0][0] and t['rhs']==1}
        for sequence in range(1,5):
            row = generations[sequence]
            for (put, flag), (get, _) in zip(puts, gets):
                addr = base + 128*((sequence-1)%2+(2 if flag == 'ack' else 0))
                (release,) = [t for t in transactions if t['pc']==put and t['addr']==addr and t['rhs']==sequence]
                row.update({flag+'_lsu': release['issue'], flag+'_l2': release['commit']})
                hits = [t for t in transactions if t['pc']==get and t['addr']==addr and t['old']==sequence]
                assert len(hits) == int(flag=='ready' or sequence<=2)
                row.update({flag+'_poll_lsu': hits[0]['issue'] if hits else None,
                            flag+'_poll_l2': hits[0]['commit'] if hits else None,
                            flag+'_poll_return': hits[0]['returned'] if hits else None})
            assert row['ready_l2'] <= row['ready_poll_return'] < row['ack_lsu'] <= row['ack_l2']
        save(out/'simx_handoff.csv', [dict(tile=s-1,**row) for s,row in generations.items()])
        save(out/'simx_fences.csv',fences)
    else:
        assert not transactions and not fences
    counts = Counter()
    for_warp = defaultdict(list)
    for_tile = defaultdict(list)
    for cycle, core, warp, block, pc, m, n, k in tcu:
        ordinal = counts[core,warp]//32
        tile = ordinal if mode=='split' else 2*ordinal+core
        counts[core,warp] += 1
        for_warp[core,warp,tile].append((m,n,k))
        for_tile[tile].append(cycle)
        assert lo <= cycle < hi and warp==block and 0<=warp<4
    # Each warp executes the complete 32-uop pattern once per tile.
    pattern = next(iter(for_warp.values()))
    assert len(pattern)==len(set(pattern))==32
    assert all(steps==pattern for steps in for_warp.values())
    assert set(for_tile)==set(range(4)) and all(len(v)==128 for v in for_tile.values())
    expected = [int(s) for s in re.search(r'tcu0=(\d+) tcu1=(\d+)',host).groups()]
    assert expected == [sum(n for (c,_),n in counts.items() if c==core) for core in (0,1)]
    rows = []
    by_consumer = {s-1: set(range(row['ready_poll_return'],row['ack_lsu'])) for s,row in generations.items()}
    by_l2 = {s-1: set(range(row['ready_poll_l2'],row['ack_l2'])) for s,row in generations.items()}
    overlaps = []
    for tile, ticks in sorted(for_tile.items()):
        distinct = set(ticks)
        prev = by_consumer.get(tile-1,set())
        for consumer_tile, window in by_consumer.items():
            l2_window = by_l2[consumer_tile]
            overlaps.append(dict(gemm_tile=tile, relu_tile=consumer_tile, issue_cycles=len(distinct & window),
                                 compute_uops=sum(c in window for c in ticks),
                                 l2_window_issue_cycles=len(distinct & l2_window),
                                 l2_window_uops=sum(c in l2_window for c in ticks),
                                 consumer_fence_issue_cycles=len(distinct & window & locks[1])))
        rows.append(dict(mode=mode,tile=tile,core=0 if mode=='split' else tile%2,first=min(ticks),last=max(ticks),
                         uops=len(ticks),issue_cycles=len(distinct),either_fence=len(distinct & (locks[0]|locks[1])),
                         consumer_fence=len(distinct & locks[1]) if mode=='split' else '',
                         scan_cycles=len(distinct & scanning),previous_consume=len(distinct & prev),
                         previous_consume_uops=sum(c in prev for c in ticks)))
    if overlaps:
        save(out/'simx_overlap.csv', overlaps)
    active_cycles={v[0] for v in tcu}
    return rows, dict(mode=mode,kmustart=lo,done=hi,kernel_cycles=hi-lo,first_core_live=min(a[0][0] for a in live),
                      last_core_idle=max(a[1][0] for a in live),host_cycles=int(re.search(r' cycles=(\d+)',host)[1]),
                      core0_fence=len(locks[0]),core1_fence=len(locks[1]),either_fence=len(locks[0]|locks[1]),
                      scan_cycles=len(scanning),actual_wgmma_uops=len(tcu),any_wgmma_issue_cycles=len(active_cycles),
                      wgmma_cycles_while_fenced=len(active_cycles & (locks[0]|locks[1])),
                      wgmma_cycles_while_scanning=len(active_cycles & scanning))


def main(out):
    tiles, summaries=[], []
    for mode in ('fused','split'):
        rows, summary=measure(out,mode)
        tiles.extend(rows)
        summaries.append(summary)
        print(summary)
    save(out/'simx_tiles.csv',tiles)
    save(out/'simx_summary.csv',summaries)


if __name__=='__main__':
    main(Path(sys.argv[1]))
