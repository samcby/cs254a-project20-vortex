"""Independent binary32 reference for both mappings of the eight-tile, 56-FMA test."""
import argparse
from pathlib import Path
from struct import Struct

F32 = Struct("<f")
U32 = Struct("<I")


def reference_bits():
    k, n = 256, 128
    state = 1
    def samples(count):
        nonlocal state
        values = []
        for _ in range(count):
            state = (1664525*state + 1013904223) & 0xffffffff
            values.append(state % 33 - 16)
        return values

    a = samples(64*k)
    a[:k] = [0]*k
    b = samples(k*n)
    b[::n] = [0]*k
    a.extend(samples(64*k))
    columns = [b[col::n] for col in range(n)]
    raw, post = [], []
    for row in range(128):
        src = a[row*k:(row+1)*k]
        for col in columns:
            v = sum(x*y for x,y in zip(src,col))/256
            raw.append(U32.unpack(F32.pack(v))[0])
            v = max(v, 0.0)
            for _ in range(56):
                # The exact binary32 input times 63/64 plus 1/32 fits in binary64 here.
                v = F32.unpack(F32.pack(v*0.984375 + 0.03125))[0]
            post.append(U32.unpack(F32.pack(v))[0])
    return raw, post


def golden():
    raw, post = reference_bits()
    h = 14695981039346656037
    counts = [0, 0, 0]
    result = []
    for i, (before, after) in enumerate(zip(raw,post), 1):
        counts[2 if before == 0 else (1 if before>>31 else 0)] += 1
        h = ((h ^ after)*1099511628211) & 0xffffffffffffffff
        if i in (8192,16384):
            result.append((i,h,*counts))
    return result


def main(path, out):
    rows = golden()
    path.write_text("elements output_hash positive negative zero\n" +
                    "".join(" ".join(map(str, r))+"\n" for r in rows))
    if out is None:
        return
    for mode in ("fused","pp"):
        split = mode == "pp"
        lines = (out/f"simx_{mode}.log").read_text().splitlines()
        assert lines[-1] == "PASSED!"
        assert f"HEAVY fmas_per_element=56 post_warps={8 if split else 4}" in lines
        assert f"PREFIX elements=8192 output_hash={rows[0][1]}" in lines
        flags = "7,8" if split else "0,0"
        assert f"FLAGS ready={flags} ack={flags}" in lines
        result, = [s for s in lines if s.startswith("RESULT ")]
        stages, = [s for s in lines if s.startswith("STAGES ")]
        assert f"output_hash={rows[1][1]} errors=0 slot_errors=0 flag_errors=0" in result
        assert f"positive={rows[1][2]} negative={rows[1][3]} zero={rows[1][4]}" in result
        tcu = (16384,0) if split else (8192,8192)
        assert f"core0=0 core1=1 tiles0={8 if split else 4} tiles1={8 if split else 4}" in stages
        assert stages.endswith(f"tcu0={tcu[0]} tcu1={tcu[1]}")
    print("SimX readbacks and tensor counts agree with the independent CPU reference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--check-simx", type=Path)
    args = parser.parse_args()
    main(args.gold, args.check_simx)
