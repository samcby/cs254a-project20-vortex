"""Validate the event stream against the queue protocol and reconstruct four handoffs."""
import csv
from pathlib import Path
import sys
import re


def dump(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    transactions, timestamps, fences, scans = [], [], [], []
    active, held = {}, {}
    for line in (out / 'simx_events.log').read_text().splitlines():
        if not line.startswith('Q '):
            continue
        _, kind, *args = line.split()
        if kind == 'RETIRE':
            continue
        cycle, *v = map(int, args)
        if kind == 'FENCE':
            cid, block, engaged, pc = v
            if engaged:
                assert (cid, block) not in held
                held[cid, block] = (cycle, pc)
            else:
                begin, orig_pc = held.pop((cid, block))
                assert orig_pc == pc and cycle > begin
                fences.append(dict(core=cid, block=block, pc=hex(pc), begin=begin,
                                   end=cycle, cycles=cycle-begin))
            continue
        if kind == 'SCAN':
            scans.append(cycle)
            continue
        if kind == 'CYCLE':
            cid, _, pc, val = v
            timestamps.append((cid, pc, cycle, val))
            continue
        if kind in ('ISSUE', 'RETURN'):
            cid, _, pc, addr, op, val = v
        else:
            hart, _, addr, op, *extra = v
            cid, thread = divmod(hart, 8 * 32)
            assert thread == 0
        key = (cid, addr, op)
        if kind == 'ISSUE':
            assert key not in active
            active[key] = dict(core=cid, pc=hex(pc), address=hex(addr), opcode=op, rhs=val, issue=cycle)
        elif kind == 'ADMIT':
            assert 'admit' not in active[key]
            active[key]['admit'] = cycle
        elif kind == 'COMMIT':
            t = active[key]
            old, rhs, new = extra
            assert rhs == t['rhs'] and (op, new) in ((5, rhs), (6, (old+rhs) % 2**32))
            t.update(commit=cycle, old=old, new=new)
        elif kind == 'RETURN':
            t = active.pop(key)
            assert t['issue'] <= t['admit'] <= t['commit'] <= cycle
            assert hex(pc) == t['pc'] and val == t['old']
            t['returned'] = cycle
            transactions.append(t)
        else:
            raise AssertionError(kind)
    assert not active and not held
    transactions.sort(key=lambda t: t['issue'])
    dump(out / 'simx_transactions.csv', transactions)
    dump(out / 'simx_fences.csv', fences)
    # The start, ready[4], ack[4] flags occupy consecutive 128-byte records.
    start, = [t for t in transactions if t['opcode'] == 5 and t['pc'] == '0x800001f8']
    base = int(start['address'], 16)
    rounds = []
    for seq in range(1, 5):
        slot = (seq - 1) % 2
        row = dict(seq=seq, slot=slot)
        for name, core, op, pc, offset in (
            ('ready', 0, 5, '0x800005d8', 1), ('ready_poll', 1, 6, '0x80000324', 1),
            ('ack', 1, 5, '0x8000045c', 5), ('ack_poll', 0, 6, '0x800004e8', 5)):
            candidates = [t for t in transactions if t['core'] == core and t['pc'] == pc and t['opcode'] == op
                          and int(t['address'], 16) == base + (slot + offset) * 128
                          and (t['rhs'] if op == 5 else t['old']) == seq]
            if name == 'ack_poll' and seq >= 3:
                assert not candidates
                candidates = [dict.fromkeys(('issue', 'admit', 'commit', 'returned'))]
            t, = candidates
            for field in ('issue', 'admit', 'commit', 'returned'):
                row[f'{name}_{field}'] = t[field]
        assert row['ready_commit'] <= row['ready_poll_commit'] <= row['ready_poll_returned'] < row['ack_issue']
        if seq <= 2:
            assert row['ack_commit'] <= row['ack_poll_commit']
        rounds.append(row)
    dump(out / 'simx_rounds.csv', rounds)
    # The short variant writes both the original "first" and the repurposed
    # "eighth" marker in round 1. span_1_to_4 uses the SECOND read of that round.
    def sample(pc):
        [(cycle, val)] = [(cy, val) for (cid, p, cy, val) in timestamps if cid == 1 and p == pc]
        assert cycle == val
        return cycle
    first, lo, hi = sample(0x80000628), sample(0x80000640), sample(0x80000664)
    host_record = (out / 'simx_host.log').read_text()
    reference = Path(__file__).resolve().parent.parent / 'results/queue_control/simx_four_w0.log'
    host = re.search(r'^WARP .+$', host_record, re.M)[0]
    assert host == re.search(r'^WARP .+$', reference.read_text(), re.M)[0]
    assert f'first_cycles={first-sample(0x800001e4)} span_1_to_4_cycles={hi-lo} ' in host
    locked = [{cycle for f in fences if f['core'] == cid
               for cycle in range(max(lo, f['begin']), min(hi, f['end']))} for cid in (0, 1)]
    print(f'Host validation and timing match; {len(transactions)} AMO transactions.')
    print(f'Statistics interval [{lo}, {hi}), {hi-lo} cycles; fence-lock cycles core 0 = {len(locked[0])}, '
          f'core 1 = {len(locked[1])}, either = {len(locked[0] | locked[1])}, '
          f'both = {len(locked[0] & locked[1])}; L2 bank scan cycles (wall-clock union) '
          f'= {len({c for c in scans if lo <= c < hi})}.')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
