"""Add a bounded operand-readiness observation to the existing bank model."""
import sys
from pathlib import Path

p=Path(sys.argv[1])/"tcu/tcu_unit.cpp"
s=p.read_text()
anchor="if (abuf_ready.at(b) && bbuf_ready && key_match) {"
assert s.count(anchor)==1
s=s.replace(anchor,r'''auto stamp = SimPlatform::instance().cycles();
      static const auto start_reason = std::getenv("BANK_TRIGGER") ? std::strtoull(std::getenv("BANK_TRIGGER"), nullptr, 10) : 0;
      if (core_->id()==0 && stamp >= start_reason && stamp < start_reason+1024) {
        unsigned mask = unsigned(!abuf_ready.at(b)) | (unsigned(!bbuf_ready) << 1) | (unsigned(!key_match) << 2);
        if (mask) std::fprintf(stderr,"reason %llu %u %u\n",(unsigned long long)stamp,r.wid,mask);
      }
      '''+anchor)
p.write_text(s)

