"""Add sparse, common-clock activity events to the unified counter overlay."""
from pathlib import Path
import sys

root = Path(sys.argv[1])


def patch(name, replacements):
    path = root / name
    body = "#include <cstdio>\n" + path.read_text()
    for old, new in replacements.items():
        if body.count(old) != 1:
            raise ValueError(f"Unexpected source in {name}: {old}")
        body = body.replace(old, new)
    path.write_text(body)


def event(kind, core="0u", detail="0u"):
    return (f'std::fprintf(stderr, "{kind} %llu %u %u\\n", '
            f'(unsigned long long)SimPlatform::instance().cycles(), {core}, {detail});')


core = "w.req.core->id()"
patch("dxa/dxa_core.cpp", {
    "w.issue_cycle = cycle_;": "w.issue_cycle = cycle_;\n    " + event("start", core),
    "++perf_stats_.transfers;": event("finish", core) + "\n      ++perf_stats_.transfers;",
    "// arb backpressure": "// arb backpressure\n    " + event("read", core),
    "lmem_ch.send(req);": "lmem_ch.send(req);\n      " + event("write", core),
})
patch("tcu/tcu_unit.cpp", {
    "if (!tpuArgs.is_setup_uop) ++perf_stats_.compute_slots;":
        "if (!tpuArgs.is_setup_uop) {\n            ++perf_stats_.compute_slots;\n            "
        + event("issue", "core_->id()", "wid") + "\n          }"
})
patch("processor.cpp", {
    "this->flush_caches();": event("flush_start") + "\n    this->flush_caches();\n    " + event("flush_end"),
    "SimPlatform::instance().reset();": "SimPlatform::instance().reset();\n  " + event("reset"),
})
