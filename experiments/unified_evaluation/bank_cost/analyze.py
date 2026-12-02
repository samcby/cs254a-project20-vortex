"""Compare matched step-entry interventions and simultaneous requests at the row port."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from summarize import records, save, require
from output_slots.analyze import read_trace


class Trace:
    def __init__(self,path):
        self.issues = defaultdict(list)
        self.waits = defaultdict(list)
        self.dx, self.tc, self.contenders = {}, {}, {}
        with gzip.open(path,"rt") as stream:
            for line in stream:
                kind,t,*args = line.split()
                t = int(t)
                if kind=="issue":
                    self.issues[int(args[0])].append(t)
                elif kind=="wait":
                    self.waits[int(args[0])].append(t)
                elif kind=="bank_dx":
                    dx,tc = (int(a,16) for a in args)
                    require(dx and t not in self.dx,"DXA mask")
                    self.dx[t]=dx
                    if tc:
                        self.contenders[t]=tc
                elif kind=="bank_tc":
                    mask = int(args[0],16)
                    require(mask and t not in self.tc,"TCU mask")
                    self.tc[t]=mask
                else:
                    raise ValueError("Unexpected event or response-side backpressure: "+line)
        self.wait_cycles = set().union(*self.waits.values())
        require(all(len(self.issues[w])==4096 for w in range(4)),"TCU work")

    def step(self,tile,k):
        off = (tile//2*16+k)*32
        ts = set().union(*(self.issues[w][off:off+32] for w in range(4)))
        a,b=min(ts),max(ts)
        silent = (set(range(a,b+1))-ts) & self.wait_cycles
        return a,b,silent


def analyze(root):
    previous = BASE/"step_cost/results"
    with (previous/"steps.csv").open() as f:
        prev = {(int(r["slots"]),int(r["tile"]),int(r["k_step"])):r for r in csv.DictReader(f)
                if r["core"]=="0" and r["seed"]=="1"}
    require((root/"effective.txt").read_bytes()==(previous/"effective.txt").read_bytes(),"hardware")
    totals,banks = [],[]
    for slots in (1,2):
        reference = Trace(root/f"s{slots}_baseline_m0.events.gz")
        prevtrace = read_trace(previous/f"slots{slots}_k256_s1.events.gz")
        prevlog = records(previous/f"slots{slots}_k256_s1.log")
        require(records(root/f"s{slots}_baseline_m0.log")==prevlog,"baseline metrics")
        for w in range(4):
            require(reference.issues[w]==prevtrace["tcu",0,w] and
                    reference.waits[w]==prevtrace["tbuf_wait",0,w],"reference timing")
        for scope,tile,steps in (("tile8",8,list(range(16))),("tile10",10,list(range(16))),
                                  ("focus",10,[7])):
            trigger = int(prev[slots,tile,steps[0]]["first"])
            for mode in range(3):
                name = f"s{slots}_{scope if mode else 'baseline'}_m{mode}"
                tr = Trace(root/(name+".events.gz")) if mode else reference
                (stage,), verify = records(root/(name+".log"))
                require(verify==prevlog[1] and all(v==0 for k,v in verify.items() if k.endswith("errors")),name)
                require(all(stage[k]==prevlog[0][0][k] for k in ("useful0","useful1","transfers")),name)
                if mode:
                    for x,y in ((tr.dx,reference.dx),(tr.tc,reference.tc),(tr.contenders,reference.contenders)):
                        require({t:v for t,v in x.items() if t<trigger}==
                                {t:v for t,v in y.items() if t<trigger},name+" arbitration prefix")
                    for x,y in ((tr.issues,reference.issues),(tr.waits,reference.waits)):
                        require(all([t for t in x[w] if t<trigger]==[t for t in y[w] if t<trigger]
                                    for w in range(4)),name+" compute prefix")
                ss=[tr.step(tile,k) for k in steps]
                a,b = ss[0][0],ss[-1][1]
                require(a==trigger,name+" first issue moved")
                silent=set.union(*(s for _,_,s in ss))
                if not mode:
                    require(len(silent)==sum(int(prev[slots,tile,k]["no_issue_tbuf"]) for k in steps),name)
                window=range(a,b+1)
                counts = defaultdict(int)
                perbank = [[0]*7 for _ in range(32)]
                streak = longest = 0
                for t in window:
                    dx=tr.dx.get(t,0)
                    grant=tr.tc.get(t,0)
                    tc=tr.contenders.get(t,grant)
                    denied=tc if tc and not grant else 0
                    streak = streak+1 if denied else 0
                    longest = max(longest,streak)
                    hit=dx & tc
                    if tc and dx:
                        require(bool(grant)==(mode==2 or (mode==1 and not hit)),name+" decision")
                    counts["dx_grant"]+=bool(dx)
                    counts["tc_request"]+=bool(tc)
                    counts["tc_grant"]+=bool(grant)
                    counts["tc_denied"]+=bool(denied)
                    counts["same_bank_denied"]+=bool(denied and hit)
                    counts["disjoint_denied"]+=bool(denied and not hit)
                    counts["denied_silent"]+=bool(denied and t in silent)
                    counts["same_bank_denied_silent"]+=bool(denied and hit and t in silent)
                    counts["dual_grant"]+=bool(dx and grant)
                    # Bank exposure counts: a held head request appears on each waiting tick.
                    for bank in range(32):
                        for j,mask in enumerate((dx,tc,grant,denied,hit if denied else 0,
                                                 (hit if denied and t in silent else 0),hit if grant else 0)):
                            perbank[bank][j] += (mask>>bank)&1
                common=dict(slots=slots,scope=scope,mode=mode,first=a,last=b)
                totals.append(dict(**common,span=b-a+1,silent=len(silent),max_consecutive_denials=longest,**counts))
                for bank,vals in enumerate(perbank):
                    banks.append(dict(**common,bank=bank,**dict(zip(
                        ("dx_request_grant","tc_head_requested","tc_granted","tc_waited","direct_overlap_denied",
                         "direct_overlap_denied_silent","overlap_granted"),vals))))
    save(root/"summary.csv",totals)
    save(root/"banks.csv",banks)


if __name__=="__main__":
    analyze(Path(sys.argv[1]))

