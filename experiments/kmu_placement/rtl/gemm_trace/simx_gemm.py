"""Relink a private SimX observer and run four-tile fusion and cross-core GEMM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'queue_trace'))
from simx_trace import insert, instrument


def observe(unit, source):
    if unit in ('cache', 'lsu_unit'):
        return instrument(unit, source)
    source = '#include <cstdio>\n' + source
    if unit == 'processor':
        source = insert(source, '  bool done;\n  int exitcode = 0;',
                        '  std::fprintf(stderr, "G START %llu\\n", (unsigned long long)SimPlatform::instance().cycles());')
        return insert(source, '  return exitcode;',
                      '  std::fprintf(stderr, "G END %llu\\n", (unsigned long long)SimPlatform::instance().cycles());')
    if unit == 'core':
        # Post-tick running state, sampled on the common simulation clock.
        return insert(source, '    ++perf_stats_.cycles;', '''
    static bool running_last[2] = {};
    unsigned cid = simobject_->id();
    bool live = this->running();
    if (running_last[cid] != live) {
      std::fprintf(stderr, "G LIVE %llu %u %u\\n", (unsigned long long)SimPlatform::instance().cycles(), cid, live);
      running_last[cid] = live;
    }''')
    if unit == 'tcu_unit':
        # tick() has already checked operand readiness and exec_done_[b].
        return insert(source, '          this->wgmma(wid, tpuArgs.fmt_s, tpuArgs.fmt_d,', '''
          if (!tpuArgs.is_setup_uop)
            std::fprintf(stderr, "G TCU %llu %u %u %u %u %u %u %u\\n",
                         (unsigned long long)now, trace->cid, wid, b, unsigned(trace->PC),
                         unsigned(tpuArgs.step_m), unsigned(tpuArgs.step_n), unsigned(tpuArgs.step_k));''')
    raise ValueError(unit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    out = p.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    work = Path(os.environ.get('PROJECT20_WORK_ROOT', Path.home() / 'cs254a/project20'))
    src = work / 'kmu-placement-rtl/vortex'
    build = src / 'build32-rtl-placement-system'
    app = build / 'tests/regression/spatial_gemm'
    runtime = build / 'sw/runtime'
    private = work / 'kmu-placement-rtl/gemm-simx-trace'
    private.mkdir(exist_ok=True)
    expected = (HERE.parent / 'system-results/kernel.sha256').read_text().split()[0]
    assert hashlib.sha256((app / 'kernel.vxbin').read_bytes()).hexdigest() == expected
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=src, text=True).strip() == '7fe19369587c087f902c3e2bc2add612aa910a95'
    flags = shlex.split((runtime / 'simx_config.stamp').read_text())
    flags = flags[:flags.index('-MMD')]
    replacements = {}
    def compile_unit(path):
        original = src / 'sim/simx' / (path + '.cpp')
        wrapper = private / original.name
        wrapper.write_text(observe(wrapper.stem, original.read_text()))
        obj = wrapper.with_suffix('.o')
        subprocess.run(['g++', *flags, '-I' + str(original.parent), '-c', wrapper, '-o', obj], check=True)
        return runtime / 'obj' / (path + '.o'), obj
    with ThreadPoolExecutor(max_workers=4) as workers:
        replacements.update(workers.map(compile_unit, ['mem/cache', 'lsu_unit', 'tcu/tcu_unit', 'core', 'processor']))
    objects = sorted((runtime / 'obj').rglob('*.o'))
    assert replacements.keys() <= set(objects)
    ram = src / 'third_party/ramulator'
    subprocess.run(['g++', '-shared', *[replacements.get(p, p) for p in objects],
                    src / 'third_party/softfloat/build/Linux-x86_64-GCC/softfloat.a',
                    '-L' + str(ram), '-Wl,-rpath,' + str(ram), '-lramulator', '-o', private / 'libsimx.so'], check=True)
    for name in ['libvortex.so', 'libvortex-simx.so']:
        shutil.copy2(runtime / name, private / name)
    for name in ['spatial_gemm', 'kernel.vxbin']:
        shutil.copy2(app / name, private / name)
    env = dict(os.environ, VORTEX_DRIVER='simx')
    for key in ('KMU_TWO_TILES', 'SIMX_FUNCTIONAL', 'VORTEX_PROFILING'):
        env.pop(key, None)
    for mode, mapping in [('split', '0,1'), ('fused', 'default')]:
        cmd = [private / 'spatial_gemm', mode, '16', '1', mapping]
        for label, libdir in [('control', runtime), ('observed', private)]:
            env['LD_LIBRARY_PATH'] = str(libdir)
            with (out / f'simx_{mode}_{label}.log').open('w') as stdout:
                if label == 'control':
                    subprocess.run(cmd, cwd=private, env=env, stdout=stdout, stderr=subprocess.STDOUT, check=True, timeout=180)
                else:
                    with (out / f'simx_{mode}_{label}.events').open('w') as events:
                        subprocess.run(cmd, cwd=private, env=env, stdout=stdout, stderr=events, check=True, timeout=180)
        base = (out / f'simx_{mode}_control.log').read_text()
        observed = (out / f'simx_{mode}_observed.log').read_text()
        assert base == observed and base.endswith('PASSED!\n')
        print(observed, flush=True)


if __name__ == '__main__':
    main()
