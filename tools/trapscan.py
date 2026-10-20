"""trapscan.py - static scan of a PS2 EE program for guest functions whose loads / stores may reach hardware
registers (addresses a masked PSP/Vita accessor would alias into low RAM).

    python trapscan.py <boot ELF> <translation dir> <hooks.def> <out dir> [--code START END] [--ram-end HEX]
                       [--guest-fn NAME,NAME,...]

--guest-fn: the HOOK names whose HLE calls the translated original (GUEST_FN); every other HOOK's body counts as
never run. Outputs in <out dir>: funcs.tsv (flagged functions: hits, kinds, constant addresses, HOOK/TRACE, live or
DEAD with the first caller that makes it live, callers), hits.tsv (every flagged access), facts.tsv (hardware
arguments, results and cells found), graph.tsv (liveness reason, callers, callees of every function).
Liveness: the closure from the entry point and from every function whose address is an initial data word, over
direct calls, tail jumps and function-address constants; DEAD = not reached that way (only computed addresses
built at run time could reach it).

Function starts come from the translation (`void fn_XXXXXXXX(R5900Ctx *c)`); a function spans to the next start.
Per function, a forward dataflow over the instructions (delay slots modelled) tracks register / stack-slot values:
  C(v)      a known 32-bit constant (lui / addiu / ori / moves / adds)
  A(i, o)   incoming argument register a0..a3 (+ offset)
  R(b)      a known constant base + an unknown index (table access)
  H         a hardware pointer of unknown offset (loaded from a cell / table that holds one, or a callee's result)
  S(o)      the stack pointer at entry + o
Interprocedural, iterated to a fixpoint: arguments a0..a3 at every direct call (jal, and j / branches leaving the
function = tail calls) that carry a hardware value, functions returning one in v0, and constant global cells written
with one. Initial data words that hold hardware addresses count as such cells.

A function is reported when a load / store address is a hardware C(v), H, or A(i, o) with argument i flagged
("odd": a constant address outside RAM that is no hardware register, usually a path-insensitive artefact).
Not seen: pointers passed through jalr calls, heap structures or registers live across unknown flow, code that is
not in the translation (overlays).
No game data is contained in this file; its outputs are (keep them in the work dir).
"""
import os
import re
import struct
import sys
from collections import defaultdict

RAM_END = 0x02000000


def nonplain(a, ram_end=None):
    """the address set hle_alias_check reports (RAM, RAM mirrors, scratchpad are plain)"""
    ram_end = ram_end or RAM_END
    a &= 0xFFFFFFFF
    top = a >> 28
    if top in (2, 3):
        return False
    if 8 <= top <= 0xB and (a & 0x1FFFFFFF) < ram_end:
        return False
    if 0x70000000 <= a < 0x70004000:
        return False
    if top == 0 and a < ram_end:
        return False
    return True


def hwreg(a):
    """the hardware register / VU memory ranges proper (physical 0x10000000-0x13FFFFFF, any segment)"""
    a &= 0xFFFFFFFF
    p = a & 0x1FFFFFFF if (a >> 28) >= 8 else a
    return 0x10000000 <= p < 0x14000000


def sx16(x):
    return x - 0x10000 if x & 0x8000 else x


TOP = None
LOADS = {0x20: 1, 0x21: 2, 0x22: 4, 0x23: 4, 0x24: 1, 0x25: 2, 0x26: 4, 0x27: 4, 0x1A: 8, 0x1B: 8, 0x37: 8,
         0x1E: 16, 0x31: 4, 0x36: 16, 0x35: 8}
FP_LOADS = {0x31, 0x36, 0x35}             # lwc1 / lqc2 / ldc1: no GPR destination
STORES = {0x28: 1, 0x29: 2, 0x2A: 4, 0x2B: 4, 0x2C: 8, 0x2D: 8, 0x2E: 4, 0x3F: 8, 0x1F: 16, 0x39: 4, 0x3E: 16,
          0x3D: 8}
BR_I = {0x04, 0x05, 0x06, 0x07, 0x14, 0x15, 0x16, 0x17}


class Insn:
    __slots__ = ("pc", "w", "op", "rs", "rt", "rd", "sa", "fn", "imm")

    def __init__(self, pc, w):
        self.pc, self.w = pc, w
        self.op = w >> 26
        self.rs = (w >> 21) & 31
        self.rt = (w >> 16) & 31
        self.rd = (w >> 11) & 31
        self.sa = (w >> 6) & 31
        self.fn = w & 63
        self.imm = w & 0xFFFF


def branch_info(i):
    """(kind, target): kind None / 'b' (conditional) / 'j' (unconditional, in-image target) / 'jr' / 'call' / 'callr'"""
    op = i.op
    if op == 0x02:
        return "j", ((i.pc + 4) & 0xF0000000) | ((i.w & 0x3FFFFFF) << 2)
    if op == 0x03:
        return "call", ((i.pc + 4) & 0xF0000000) | ((i.w & 0x3FFFFFF) << 2)
    if op == 0 and i.fn == 0x08:
        return "jr", None
    if op == 0 and i.fn == 0x09:
        return "callr", None
    tgt = (i.pc + 4 + (sx16(i.imm) << 2)) & 0xFFFFFFFF
    if op in BR_I:
        if op == 0x04 and i.rs == 0 and i.rt == 0:
            return "j", tgt                  # b
        return "b", tgt
    if op == 0x01 and i.rt in (0, 1, 2, 3, 0x10, 0x11, 0x12, 0x13):
        if i.rt in (0x11,) and i.rs == 0:     # bal
            return "call", tgt
        return ("call" if i.rt >= 0x10 else "b"), tgt
    if op in (0x10, 0x11, 0x12) and i.rs == 8:
        return "b", tgt
    return None, None


def dest_reg(i):
    op = i.op
    if op == 0:
        if i.fn in (0x08, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x0C, 0x0D, 0x0F, 0x11, 0x13,
                    0x30, 0x31, 0x32, 0x33, 0x34, 0x36):
            return None                      # jr, mult/div (hi/lo), syscall, break, sync, mthi/mtlo, traps
        return i.rd
    if op in (0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x18, 0x19):
        return i.rt
    if op in LOADS and op not in FP_LOADS:
        return i.rt
    if op == 0x1C:
        if i.fn in (0x18, 0x19, 0x20, 0x21, 0x22, 0x23):   # mult1/multu1 write rd too; div1 none
            return i.rd
        if i.fn in (0x1A, 0x1B, 0x11, 0x13):
            return None
        return i.rd
    if op == 0x03:
        return 31
    if op == 0x10 and i.rs == 0:
        return i.rt
    if op == 0x11 and i.rs in (0, 2):
        return i.rt
    if op == 0x12 and i.rs in (1, 2):
        return i.rt
    if op == 0x01 and i.rt >= 0x10:
        return 31
    return None


def add(a, b):
    if a is TOP or b is TOP:
        x = a if b is TOP else b
        if x is not TOP and x[0] == "C" and x[1] >= 0x00100000:
            return ("R", x[1])                 # constant base + unknown
        if x is not TOP and x[0] == "R":
            return x
        if x is not TOP and x[0] == "H":
            return x
        return TOP
    if a[0] == "C" and b[0] == "C":
        return ("C", (a[1] + b[1]) & 0xFFFFFFFF)
    if b[0] == "C":
        a, b = b, a
    if a[0] == "C":
        k = a[1]
        if b[0] == "A":
            return ("A", b[1], (b[2] + k) & 0xFFFFFFFF)
        if b[0] == "S":
            return ("S", (b[1] + k) & 0xFFFFFFFF)
        if b[0] == "R":
            return ("R", (b[1] + k) & 0xFFFFFFFF)
        if b[0] == "H":
            return b
    if a[0] == "H" or b[0] == "H":
        return ("H",)
    if a[0] == "R" or b[0] == "R":
        return a if a[0] == "R" else b
    return TOP


def merge(s1, s2):
    """state = (regs tuple, stack dict); returns merged state"""
    r1, k1 = s1
    r2, k2 = s2
    regs = tuple(x if x == y else TOP for x, y in zip(r1, r2))
    stk = {o: v for o, v in k1.items() if k2.get(o) == v}
    return regs, stk


class Program:
    def __init__(self, elf, code_lo, code_hi):
        d = open(elf, "rb").read()
        phoff, = struct.unpack_from("<I", d, 0x1C)
        phnum, = struct.unpack_from("<H", d, 0x2C)
        self.segs = []
        for k in range(phnum):
            t, off, va, pa, fsz, msz, fl, al = struct.unpack_from("<8I", d, phoff + 32 * k)
            if t == 1 and fsz and va < 0x01000000:      # main program only (no overlay windows)
                self.segs.append((va, d[off:off + fsz], msz))
        self.code_lo, self.code_hi = code_lo, code_hi

    def word(self, a):
        for va, b, msz in self.segs:
            if va <= a and a + 4 <= va + len(b):
                return struct.unpack_from("<I", b, a - va)[0]
        return None

    def data_hw_words(self, ram_end):
        """initial data words (outside the code range) that hold a non-plain address with a hardware range"""
        out = {}
        for va, b, msz in self.segs:
            for o in range(0, len(b) - 3, 4):
                a = va + o
                if self.code_lo <= a < self.code_hi:
                    continue
                w = struct.unpack_from("<I", b, o)[0]
                if hwreg(w):
                    out[a] = w
        return out


def load_functions(trans_dir):
    """{start: set of label addresses} of the translated functions (the translation's labels are the branch targets
    it keeps inside a function; a function may extend past the start of another one)"""
    rx = re.compile(r"^void fn_([0-9a-f]{8})\(R5900Ctx \*c\)$", re.M)
    lab = re.compile(r"^L_([0-9a-f]{8}):;", re.M)
    out = {}
    for n in sorted(os.listdir(trans_dir)):
        if n.endswith(".c"):
            t = open(os.path.join(trans_dir, n)).read()
            ms = list(rx.finditer(t))
            for k, m in enumerate(ms):
                end = ms[k + 1].start() if k + 1 < len(ms) else len(t)
                out[int(m.group(1), 16)] = set(int(x, 16) for x in lab.findall(t, m.end(), end))
    return out


def load_hooks(path):
    hooks, traces = {}, {}
    for m in re.finditer(r"^\s*(HOOK|TRACE)\(\s*([0-9a-f]{8})\s*,\s*(\w+)", open(path).read(), re.M):
        (hooks if m.group(1) == "HOOK" else traces)[int(m.group(2), 16)] = m.group(3)
    return hooks, traces


class Scan:
    def __init__(self, prog, fns, ram_end):
        self.p, self.ram_end = prog, ram_end
        self.starts = sorted(fns)
        self.labels = fns
        self.sset = set(self.starts)
        self.cfg = {f: self.build_cfg(f) for f in self.starts}
        self.arg_hw = defaultdict(set)        # fn -> {arg index}
        self.arg_why = {}                     # (fn, i) -> (caller, pc, value)
        self.ret_hw = {}                      # fn -> why
        self.cells = dict(prog.data_hw_words(ram_end))   # const address -> hw value (initial data or stores)
        self.cell_why = {a: "data" for a in self.cells}
        self.cell_sorted = sorted(self.cells)
        self.hits = {}                        # fn -> list of (pc, kind, value, ld/st)
        self.callers = defaultdict(set)
        self.calls = defaultdict(set)
        self.refs = defaultdict(set)          # fn -> function addresses it builds as constants

    def is_hwv(self, v):
        if v is TOP:
            return False
        if v[0] == "C":
            return nonplain(v[1], self.ram_end) and v[1] >= 0x02000000 and hwreg(v[1])
        return v[0] == "H"

    def cell_near(self, lo, hi):
        import bisect
        k = bisect.bisect_left(self.cell_sorted, lo)
        return k < len(self.cell_sorted) and self.cell_sorted[k] < hi

    def build_cfg(self, f):
        """instructions reachable from the start and from every label of the function: (insns, binfo, prevbr, succ,
        exits); prevbr[k] = branch info of the instruction before k when k is its delay slot"""
        labels = self.labels[f] | {f}
        lo, hi = self.p.code_lo, self.p.code_hi
        seen = set()
        roots = [f] + sorted(labels - {f})
        for r in roots:
            pc = r
            while lo <= pc < hi and pc not in seen:
                seen.add(pc)
                kind, tgt = branch_info(Insn(pc, self.p.word(pc) or 0))
                if kind is None:
                    pc += 4
                    continue
                seen.add(pc + 4)
                if kind in ("call", "callr", "b"):
                    pc += 8
                    continue
                break
        pcs = sorted(seen)
        idx = {pc: k for k, pc in enumerate(pcs)}
        ins = [Insn(pc, self.p.word(pc) or 0) for pc in pcs]
        binfo = [branch_info(i) for i in ins]
        n = len(ins)
        prevbr = [None] * n
        succ = [[] for _ in range(n)]
        exits = []
        for k in range(n):
            pc = pcs[k]
            pk = idx.get(pc - 4)
            if pk is not None and binfo[pk][0] is not None:
                prevbr[k] = binfo[pk]
                kind, tgt = binfo[pk]
                if kind in ("call", "callr", "b") and pc + 4 in idx:
                    succ[k].append(idx[pc + 4])
                if kind in ("b", "j") and tgt is not None:
                    if tgt in labels and tgt in idx:
                        succ[k].append(idx[tgt])
                    else:
                        exits.append((k, "tail", tgt))
                continue
            if pc + 4 in idx:
                succ[k].append(idx[pc + 4])
        return ins, binfo, prevbr, succ, exits

    def analyse(self, f, record):
        ins, binfo, prevbr, succ, exits = self.cfg[f]
        n = len(ins)
        if n == 0:
            return False
        entry = (tuple([TOP] * 4 + [("A", j, 0) for j in range(4)] + [TOP] * 21 + [("S", 0)] + [TOP] * 2), {})
        regs0 = list(entry[0])
        regs0[0] = ("C", 0)
        entry = (tuple(regs0), {})
        state = [None] * n
        state[0] = entry
        work = [0]
        out_state = [None] * n
        changed = False
        seeded = set()
        while True:
            while work:
                k = work.pop()
                self.precall = None
                st = self.step(f, ins[k], state[k], prevbr[k], record)
                out_state[k] = self.precall or st
                for t in succ[k]:
                    if state[t] is None:
                        state[t] = st
                        work.append(t)
                    else:
                        m = merge(state[t], st)
                        if m != state[t]:
                            state[t] = m
                            work.append(t)
            # unreached instructions (jump tables, unknown flow): start them from an unknown state once
            un = [k for k in range(n) if state[k] is None and k not in seeded]
            if not un:
                break
            k = un[0]
            seeded.add(k)
            state[k] = (tuple([("C", 0)] + [TOP] * 31), {})
            work.append(k)
        # interprocedural facts
        for k in range(n):
            if out_state[k] is None:
                continue
            pb = prevbr[k]
            if pb is not None and pb[0] == "call":
                changed |= self.call_args(f, pb[1], out_state[k], ins[k].pc - 4)
            if pb is not None and pb[0] == "jr" and (self.p.word(ins[k].pc - 4) >> 21) & 31 == 31:
                v = out_state[k][0][2]
                if self.is_hwv(v) and f not in self.ret_hw:
                    self.ret_hw[f] = (ins[k].pc - 4, v)
                    changed = True
                if v is not TOP and v[0] == "A" and ("retarg", f) not in self.arg_why:
                    self.arg_why[("retarg", f)] = v[1]   # returns its argument (+offset): result hw when the arg is
        for k, kind, tgt in exits:
            if out_state[k] is not None and tgt in self.sset:
                changed |= self.call_args(f, tgt, out_state[k], ins[k].pc - 4)
        return changed

    def call_args(self, f, tgt, st, pc):
        changed = False
        if tgt not in self.sset:
            return False
        self.calls[f].add(tgt)
        self.callers[tgt].add(f)
        regs = st[0]
        for j in range(4):
            v = regs[4 + j]
            hw = self.is_hwv(v) or (v is not TOP and v[0] == "A" and v[1] in self.arg_hw[f])
            if hw and j not in self.arg_hw[tgt]:
                self.arg_hw[tgt].add(j)
                self.arg_why[(tgt, j)] = (f, pc, v)
                changed = True
        return changed

    def access(self, f, i, addr, kind, record):
        """flag + the value a load yields"""
        hit = None
        res = TOP
        if addr is TOP:
            return TOP
        t = addr[0]
        if t == "C":
            a = addr[1]
            if nonplain(a, self.ram_end):
                hit = ("const" if hwreg(a) else "odd", a)
            elif a in self.cells:
                cv = self.cells[a]
                res = ("C", cv) if self.cell_why.get(a) == "data" else ("H",)
        elif t == "H":
            hit = ("hwptr", None)
        elif t == "A":
            if addr[1] in self.arg_hw[f]:
                hit = ("arg%d" % addr[1], addr[2])
        elif t == "R":
            b = addr[1]
            if nonplain(b, self.ram_end) and hwreg(b):
                hit = ("const+idx", b)
            elif self.cell_near(b, b + 0x100):
                res = ("H",)
        elif t == "S":
            pass
        if hit and record is not None:
            record.append((i.pc, kind, hit))
        return res

    def step(self, f, i, st, pb, record):
        regs, stk = st
        regs = list(regs)
        op = i.op
        d = dest_reg(i)
        val = TOP
        rs, rt = regs[i.rs], regs[i.rt]
        if op == 0x0F:
            val = ("C", (i.imm << 16) & 0xFFFFFFFF)
        elif op in (0x09, 0x08, 0x19, 0x18):
            val = add(rs, ("C", sx16(i.imm) & 0xFFFFFFFF))
        elif op == 0x0D:
            if rs is not TOP and rs[0] == "C":
                val = ("C", rs[1] | i.imm)
            elif i.imm == 0:
                val = rs
        elif op == 0 and i.fn in (0x21, 0x2D, 0x20, 0x2C):
            val = rs if i.rt == 0 else rt if i.rs == 0 else add(rs, rt)
        elif op == 0 and i.fn == 0x25:
            if i.rt == 0:
                val = rs
            elif i.rs == 0:
                val = rt
            elif rs is not TOP and rt is not TOP and rs[0] == "C" and rt[0] == "C":
                val = ("C", rs[1] | rt[1])
        elif op == 0 and i.fn in (0x23, 0x2F) and i.rt == 0:
            val = rs
        elif op == 0x1C and i.fn == 0x29 and i.sa == 0x12:     # por
            val = rs if i.rt == 0 else rt if i.rs == 0 else TOP
        elif op == 0x1C and i.fn == 0x28 and i.sa == 0x12 and i.rt == 0:   # paddub? (no) - keep TOP
            val = TOP
        elif op == 0 and i.fn in (0x0A, 0x0B):                # movz / movn: rd keeps or becomes rs
            old = regs[i.rd]
            val = old if old == rs else TOP
        if op in LOADS:
            addr = add(rs, ("C", sx16(i.imm) & 0xFFFFFFFF))
            if addr is not TOP and addr[0] == "S" and op not in FP_LOADS:
                val = stk.get(addr[1], TOP) if LOADS[op] >= 4 else TOP
                self.access(f, i, addr, "ld", record)
            else:
                val = self.access(f, i, addr, "ld", record)
                if LOADS[op] < 4:
                    val = TOP
        elif op in STORES:
            addr = add(rs, ("C", sx16(i.imm) & 0xFFFFFFFF))
            self.access(f, i, addr, "st", record)
            if addr is not TOP and addr[0] == "S":
                stk = dict(stk)
                o = addr[1]
                for kk in [x for x in stk if abs(x - o) < 16]:
                    del stk[kk]
                if op not in (0x39, 0x3E, 0x3D) and STORES[op] >= 4:
                    stk[o] = rt
            elif addr is not TOP and addr[0] == "C" and op not in (0x39, 0x3E, 0x3D):
                if self.is_hwv(rt) and addr[1] not in self.cells and not nonplain(addr[1], self.ram_end):
                    self.cells[addr[1]] = rt[1] if rt[0] == "C" else 0
                    self.cell_why[addr[1]] = ("store", f, i.pc)
                    self.cell_sorted = sorted(self.cells)
                    self.dirty = True
        if d is not None and d != 0:
            regs[d] = val
            if val is not TOP and val[0] == "C" and val[1] in self.sset and val[1] != f:
                self.refs[f].add(val[1])
        # call: after the delay slot the caller-saved registers are unknown, v0 = hw when the callee returns one
        if pb is not None and pb[0] in ("call", "callr"):
            tgt = pb[1]
            argv = regs[4:8]
            self.precall = (tuple(regs), stk)
            for r in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 31):
                regs[r] = TOP
            if tgt in self.ret_hw:
                regs[2] = ("H",)
            elif tgt is not None and ("retarg", tgt) in self.arg_why:
                j = self.arg_why[("retarg", tgt)]
                v = argv[j]
                if self.is_hwv(v):
                    regs[2] = ("H",)
                elif v is not TOP and v[0] == "A":
                    regs[2] = v
        return tuple(regs), stk

    def run(self, max_rounds=12):
        for rnd in range(max_rounds):
            self.dirty = False
            ch = False
            for f in self.starts:
                ch |= self.analyse(f, None)
            print("round %d: args %d ret %d cells %d" % (rnd, sum(len(v) for v in self.arg_hw.values()),
                                                         len(self.ret_hw), len(self.cells)), file=sys.stderr)
            if not ch and not self.dirty:
                break
        for f in self.starts:
            rec = []
            self.analyse(f, rec)
            if rec:
                self.hits[f] = rec


def liveness(sc, prog, entry, hooks, guest_called):
    """alive = closure from the entry and every function whose address is an initial data word, over direct calls,
    tail jumps and address constants of alive functions; a HOOK's translated body runs only via GUEST_FN"""
    data_refs = set()
    for va, b, msz in prog.segs:
        for o in range(0, len(b) - 3, 4):
            a = va + o
            if prog.code_lo <= a < prog.code_hi:
                continue
            w = struct.unpack_from("<I", b, o)[0]
            if w in sc.sset:
                data_refs.add(w)
    alive, why = set(), {}
    work = []
    for r in [entry] + sorted(data_refs):
        if r in sc.sset and r not in alive:
            alive.add(r)
            why[r] = "entry" if r == entry else "data"
            work.append(r)
    while work:
        f = work.pop()
        if f in hooks and hooks[f] not in guest_called:
            continue                       # replaced by HLE: its body (and what only it calls) never runs
        for g in sc.calls[f] | sc.refs[f]:
            if g not in alive:
                alive.add(g)
                why[g] = "fn_%08x" % f
                work.append(g)
    return alive, why, data_refs


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    elf, trans, hooks_def, out = argv[1:5]
    code = (0x00180000, None)
    ram_end = RAM_END
    if "--code" in argv:
        k = argv.index("--code")
        code = (int(argv[k + 1], 16), int(argv[k + 2], 16))
    if "--ram-end" in argv:
        ram_end = int(argv[argv.index("--ram-end") + 1], 16)
    fns = load_functions(trans)
    starts = sorted(fns)
    hi = code[1] or (starts[-1] + 0x1000)
    prog = Program(elf, code[0], hi)
    hooks, traces = load_hooks(hooks_def)
    sc = Scan(prog, fns, ram_end)
    sc.run()
    guest_called = set()
    if "--guest-fn" in argv:
        guest_called = set(argv[argv.index("--guest-fn") + 1].split(","))
    entry = struct.unpack_from("<I", open(elf, "rb").read(), 0x18)[0]
    alive, lwhy, data_refs = liveness(sc, prog, entry, hooks, guest_called)
    print("entry %08x in starts %s, data refs %d, alive %d, call edges %d, ref edges %d" % (entry, entry in sc.sset, len(data_refs), len(alive), sum(len(v) for v in sc.calls.values()), sum(len(v) for v in sc.refs.values())), file=sys.stderr)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hits.tsv"), "w") as fo:
        for f in sorted(sc.hits):
            for pc, kind, hit in sc.hits[f]:
                fo.write("fn_%08x\t%08x\t%s\t%s\t%s\n" % (f, pc, kind, hit[0],
                                                       "" if hit[1] is None else "%08x" % hit[1]))
    with open(os.path.join(out, "facts.tsv"), "w") as fo:
        for (g, j), why in sorted((k, v) for k, v in sc.arg_why.items() if k[0] != "retarg"):
            fo.write("arg\tfn_%08x\ta%d\tfrom fn_%08x @%08x %r\n" % (g, j, why[0], why[1], why[2]))
        for g, why in sorted(sc.ret_hw.items()):
            fo.write("ret\tfn_%08x\t@%08x %r\n" % (g, why[0], why[1]))
        for a, why in sorted(sc.cell_why.items()):
            if why != "data":
                fo.write("cell\t%08x\tfn_%08x @%08x\n" % (a, why[1], why[2]))
        for a in sorted(a for a, w in sc.cell_why.items() if w == "data"):
            fo.write("datacell\t%08x\t%08x\n" % (a, sc.cells[a]))
    with open(os.path.join(out, "funcs.tsv"), "w") as fo:
        for f in sorted(sc.hits):
            kinds = sorted(set(h[0] for _, _, h in sc.hits[f]))
            addrs = sorted(set("%08x" % h[1] for _, _, h in sc.hits[f] if h[1] is not None and h[0] != "arg0"
                               and not h[0].startswith("arg")))
            tag = "HOOK:" + hooks[f] if f in hooks else ("TRACE:" + traces[f] if f in traces else "")
            if f in hooks and hooks[f] in guest_called:
                tag += "(GUEST_FN)"
            tag = (tag + " " if tag else "") + ("live<" + lwhy[f] if f in alive else "DEAD")
            fo.write("fn_%08x\t%d\t%s\t%s\t%s\t%s\n" % (f, len(sc.hits[f]), ",".join(kinds), " ".join(addrs[:8]), tag,
                                                    " ".join("fn_%08x" % x for x in sorted(sc.callers[f])[:6])))
    with open(os.path.join(out, "graph.tsv"), "w") as fo:
        for f in starts:
            fo.write("fn_%08x\t%s\t%s\t%s\n" % (f, lwhy.get(f, "DEAD"), " ".join("fn_%08x" % g for g in sorted(sc.callers[f])),
                                               " ".join("fn_%08x" % g for g in sorted(sc.calls[f] | sc.refs[f]))))
    print("functions %d, flagged %d" % (len(starts), len(sc.hits)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
