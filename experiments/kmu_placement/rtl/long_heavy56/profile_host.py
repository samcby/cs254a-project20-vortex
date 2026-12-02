"""Sample user-space instruction pointers in a running long-stream simulation (Linux x86-64)."""
import argparse
import bisect
import collections
import csv
import ctypes
import fcntl
import mmap
import os
from pathlib import Path
import struct
import subprocess
import time


def sample(tids, duration):
    # perf_event_open: PERF_TYPE_SOFTWARE, PERF_COUNT_SW_CPU_CLOCK, PERF_SAMPLE_IP.
    perf = ctypes.CDLL(None, use_errno=True)
    attr = ctypes.create_string_buffer(128)
    struct.pack_into("<IIQQQQQ", attr, 0, 1, 128, 0, 2_000_000, 1, 0, 1 | 1 << 5 | 1 << 6)
    rings = {}
    for tid in tids:
        fd = perf.syscall(298, ctypes.byref(attr), tid, -1, -1, 0)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "perf_event_open")
        ring = mmap.mmap(fd, mmap.PAGESIZE * 17, flags=mmap.MAP_SHARED,
                         prot=mmap.PROT_READ | mmap.PROT_WRITE)
        rings[tid] = fd, ring
        fcntl.ioctl(fd, 0x2400, 0)
    time.sleep(duration)
    result = collections.Counter()
    for tid, (fd, ring) in rings.items():
        fcntl.ioctl(fd, 0x2401, 0)
        head, tail, offset, size = struct.unpack_from("<QQQQ", ring, 1024)
        assert head - tail <= size
        data = (ring[offset:offset+size] * 2)[tail % size:tail % size + head-tail]
        pos = 0
        while pos < len(data):
            kind, _, length = struct.unpack_from("<IHH", data, pos)
            if kind == 9:
                ip, = struct.unpack_from("<Q", data, pos + 8)
                result[tid, ip] += 1
            if kind == 2 or not length:
                raise ValueError("Lost samples in perf ring")
            pos += length
        ring.close()
        os.close(fd)
    return result


def main(args):
    proc = Path("/proc") / str(args.pid)
    maps = []
    for line in (proc / "maps").read_text().splitlines():
        cols = line.split(maxsplit=5)
        if len(cols) == 6 and "x" in cols[1] and cols[5].startswith("/"):
            start, end = [int(n, 16) for n in cols[0].split("-")]
            maps.append((start, end, int(cols[2], 16), Path(cols[5])))
    assert any(lib.name == "librtlsim.so" and lib.parent.name == "long-observer-O1" for *_,lib in maps)
    # Sleepers need no PMU file descriptors. Include every previously active thread.
    tids = []
    for info in (proc / "task").iterdir():
        fields = (info / "stat").read_text().rsplit(")", 1)[1].split()
        if int(fields[11]) + int(fields[12]) > 5:
            tids.append(int(info.name))
    samples = sample(tids, args.seconds)
    if not samples:
        raise RuntimeError("No user-space software CPU-clock samples")
    symbols = {}
    counts = collections.Counter()
    for (tid, ip), n in samples.items():
        where = next(((ip-start+off, lib) for start,end,off,lib in maps if start <= ip < end), None)
        if where is None:
            counts[tid, "[unknown]", "[unknown]"] += n
            continue
        address, lib = where
        if lib not in symbols:
            def load(extra):
                lines = subprocess.check_output(["nm","-n","-C","--defined-only",*extra,lib],
                                                text=True, stderr=subprocess.DEVNULL).splitlines()
                pairs = [line.split(maxsplit=2) for line in lines]
                return [(int(addr,16), name) for addr,kind,name in (p for p in pairs if len(p)==3)
                        if kind in ("T","t","W","w","i","I")]
            pairs = sorted(load([]) or load(["-D"]))
            symbols[lib] = [p[0] for p in pairs], [p[1] for p in pairs]
        addresses, names = symbols[lib]
        idx = bisect.bisect_right(addresses, address) - 1
        counts[tid, lib.name, names[idx] if idx >= 0 else "[unknown]"] += n
    with args.out.open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["thread", "library", "function", "samples"])
        for key,n in counts.most_common():
            table.writerow([*key,n])
    print(f"{sum(counts.values())} samples in {args.seconds:g}s, {len(tids)} threads")
    for (tid,lib,name),n in counts.most_common(8):
        print(tid, lib, name[:105], n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pid", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=2.0)
    main(p.parse_args())
