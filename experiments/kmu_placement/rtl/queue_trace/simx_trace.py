"""Build and run a read-only, four-round queue observer against an existing SimX build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess


def insert(source, marker, observation):
    if source.count(marker) != 1:
        raise ValueError(f"observation site changed: {marker}")
    return source.replace(marker, observation + "\n" + marker)


def instrument(unit, source):
    source = '#include <cstdio>\n#define QNUM(x) static_cast<unsigned long long>(x)\n' + source
    if unit == 'lsu_unit':
        source = insert(source, 'state.fence.engage(trace);', '''
        std::fprintf(stderr, "Q FENCE %llu %u %u 1 %llu\\n",
            QNUM(SimPlatform::instance().cycles()), trace->cid, b, QNUM(trace->PC));''')
        source = insert(source, 'bool released = state.fence.try_release', 'auto* held_trace = state.fence.trace();')
        source = insert(source, 'DT(3, this->name() << " fence-unlock:', '''
            std::fprintf(stderr, "Q FENCE %llu %u %u 0 %llu\\n",
                QNUM(SimPlatform::instance().cycles()), held_trace->cid, b, QNUM(held_trace->PC));''')
        source = insert(source, 'core_->lmem_switch(b)->ReqIn.send(lsu_req);', '''
        if (is_amo) for (unsigned i = 0; i < beat_n; ++i) {
            if (!lsu_req.mask.test(i)) continue;
            auto& e = state.addr_list.at(t0 + i);
            std::fprintf(stderr, "Q ISSUE %llu %u %llu %llu %llu %u %llu\\n",
                QNUM(SimPlatform::instance().cycles()), trace->cid, QNUM(trace->uuid),
                QNUM(trace->PC), QNUM(e.addr), unsigned(lsu_req.op), QNUM(e.data));
        }''')
        source = insert(source, '// Format the loaded value at low bits per RISC-V load semantics.', '''
            if (auto* amo = std::get_if<AmoType>(&trace->op_type)) {
                std::fprintf(stderr, "Q RETURN %llu %u %llu %llu %llu %u %llu\\n",
                    QNUM(SimPlatform::instance().cycles()), trace->cid, QNUM(trace->uuid),
                    QNUM(trace->PC), QNUM(lane_info.addr), unsigned(amo_to_memop(*amo)), QNUM(read_data));
            }''')
    if unit == 'cache':
        source = insert(source, 'this->processFlush();', '''
      if (config_.is_llc)
        std::fprintf(stderr, "Q SCAN %llu %u\\n", QNUM(SimPlatform::instance().cycles()), bank_id_);''')
        source = insert(source, 'DT(3, this->name() << " core-req: " << core_req);', '''
      if (config_.is_llc && memop_is_atomic(core_req.op))
        std::fprintf(stderr, "Q ADMIT %llu %u %llu %llu %u\\n",
            QNUM(SimPlatform::instance().cycles()), core_req.hart_id, QNUM(core_req.uuid),
            QNUM(core_req.addr), unsigned(core_req.op));''')
        source = insert(source, 'sector_merge(hit_sec, store_block, byteen);', '''
      std::fprintf(stderr, "Q COMMIT %llu %u %llu %llu %u %llu %llu %llu\\n",
          QNUM(SimPlatform::instance().cycles()), hid, QNUM(bank_req.uuid),
          QNUM(bank_req.addr), unsigned(op), QNUM(old_word), QNUM(rhs), QNUM(rmw.new_word));''')
    if unit == 'csr_unit':
        source = insert(source, 'DT(3, "csr-unit process: op=" << csr_type << ", " << *trace);', '''
  if (csr_addr == VX_CSR_MCYCLE && tmask.test(0))
    std::fprintf(stderr, "Q CYCLE %llu %u %llu %llu %llu\\n", QNUM(SimPlatform::instance().cycles()),
        trace->cid, QNUM(trace->uuid), QNUM(trace->PC), QNUM(rd_data[0].i));''')
    if unit == 'core':
        source = insert(source, 'if (trace->eop && trace->instr_ptr->fcsr_writes()) {', '''
      if (trace->eop && trace->PC >= 0x80000200 && trace->PC < 0x80000700)
        std::fprintf(stderr, "Q RETIRE %llu %u %llu %llu\\n", QNUM(SimPlatform::instance().cycles()),
            trace->cid, QNUM(trace->uuid), QNUM(trace->PC));''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get('PROJECT20_WORK_ROOT', Path.home() / 'cs254a/project20'))
    src = work / 'kmu-placement-rtl/vortex'
    runtime = src / 'build32-rtl-placement-system/sw/runtime'
    app = work / 'kmu-placement-rtl/queue-four-rounds/warp_tile_queue'
    observer = work / 'kmu-placement-rtl/queue-simx-trace'
    observer.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    for line in (here.parent / 'results/queue_control/short_images.sha256').read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((app / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Unexpected input image {name}')
    stamp = runtime / 'simx_config.stamp'
    flags = shlex.split(stamp.read_text())
    # Remove upstream dependency-file flags so compilation cannot touch the build tree.
    flags = flags[:flags.index('-MMD')]
    (out / 'simx_build_flags.txt').write_text(shlex.join(flags) + '\n')
    replacements = {}
    for path in ('lsu_unit', 'csr_unit', 'mem/cache', 'core'):
        original = src / 'sim/simx' / (path + '.cpp')
        wrapper = observer / original.name
        wrapper.write_text(instrument(original.stem, original.read_text()))
        replacements[runtime / 'obj' / (path + '.o')] = (wrapper, original.parent)

    def compile_one(pair):
        wrapper, includes = pair
        subprocess.run(['g++', *flags, '-I' + str(includes), '-c', wrapper, '-o', wrapper.with_suffix('.o')], check=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compile_one, replacements.values()))
    objects = sorted((runtime / 'obj').rglob('*.o'))
    assert replacements.keys() <= set(objects)
    objects = [replacements[p][0].with_suffix('.o') if p in replacements else p for p in objects]
    ram = src / 'third_party/ramulator'
    subprocess.run(['g++', '-shared', *objects, src / 'third_party/softfloat/build/Linux-x86_64-GCC/softfloat.a',
                    '-L' + str(ram), '-Wl,-rpath,' + str(ram), '-lramulator', '-o', observer / 'libsimx.so'], check=True)
    for lib in ('libvortex.so', 'libvortex-simx.so'):
        shutil.copy2(runtime / lib, observer / lib)
    env = dict(os.environ, VORTEX_DRIVER='simx', LD_LIBRARY_PATH=str(observer))
    for name in ('SIMX_FUNCTIONAL', 'VORTEX_PROFILING'):
        env.pop(name, None)
    with (out / 'simx_events.log').open('w') as stderr, (out / 'simx_host.log').open('w') as stdout:
        subprocess.run([app / 'warp_tile_queue', '2', '0', '1', '32'], cwd=app,
                       env=env, stderr=stderr, stdout=stdout, check=True, timeout=180)


if __name__ == '__main__':
    main()
