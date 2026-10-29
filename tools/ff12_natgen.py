#!/usr/bin/env python3
"""ff12_natgen.py <translation dir> <out.c> <fn_XXXXXXXX | XXXXXXXX>...

--natx: "locals mode" natives of translated EE functions (the core's prepare_gen --native mechanism: y_nat_<addr>).
The back-end's v0 code keeps every EE register in the context (c->r[], c->fpr[], c->vu0) and clamps every float
operand and result (exact, but each FPU / VU0 macro lane is a VFP -> core -> VFP round trip, and every guest store
through the RAM window forces the registers to be re-read). This tool rewrites a translated function's own text, statement by
statement, so that:
  - the GPRs used only as 64-bit values (c->r[N].d[0]), the FPRs, FCR31 and the VU0 VF registers / ACC (by lane) live in C
    locals: loaded at entry, stored back at every return and around every call that may read or write the context
    (other guest functions, rc_dispatch, VCALLMS, the loop safe point's slow path);
  - a float operand is clamped (f_in / vu0_clamp) only when it is not known clean: a value is clean when it was made
    by an FPU / VU0 arithmetic instruction (finite, not denormal: under the EE model's round-toward-zero + flush-to-zero
    no result can be an infinity, a NaN or a denormal; the host, without flush-to-zero, keeps the result clamp). Clean
    is tracked per FPR / VF lane through the function's control flow (labels meet their gotos; a fixpoint for loops);
    after a call everything is unclean again;
  - the RAM window's base / mask are held in locals (NT_* accessors: the same addresses as rt_*);
  - every backward goto keeps the loop safe point (RC_BACKEDGE_AT: hle_where, the counter, the slow path).
Same operations in the same order on the same values: guest-visible results are bit-identical by construction; the
check variant (natc_<addr>, --natx 2: the native, then the original from the same state, compared) verifies it.
Fails (exit 1) on any construct it does not know, rather than guess.

Output: one C unit (game-derived: generated from the user's translation; local only, never committed). The pack's
src/ff12_natx.c holds the switch and the check mode; the list of natives goes to pack.toml [build] natives.
"""
import os
import re
import sys

WHITE_C_CALLS = {"vu0_rnext", "vu0_clip",          # helpers taking c that touch only c->vu0.vi / HI / LO (memory)
                 "rt_mult", "rt_multu", "rt_div", "rt_divu", "rt_madd", "rt_maddu"}
ACCESSORS = {"rt_" + x for x in "lb lh lw ld sb sh sw sd lq sq lwl lwr ldl ldr swl swr sdl sdr".split()}
UNKNOWN_CALL = re.compile(r"\b([A-Za-z_]\w*)\(c[,)]")


class Fail(Exception):
    pass


# ------------------------------------------------------------------ parsing the translated body into a tree
def parse(body):
    """nodes: ('stmt', text) | ('label', addr) | ('block', [nodes]) | ('if', cond, node)"""
    pos = [0]
    n = len(body)

    def ws():
        while pos[0] < n and body[pos[0]] in " \t\r\n":
            pos[0] += 1

    def paren_end(i):                                  # body[i] == '(' -> index after the matching ')'
        d = 0
        while i < n:
            ch = body[i]
            if ch == '"':
                i = body.index('"', i + 1)
            elif ch == "(":
                d += 1
            elif ch == ")":
                d -= 1
                if d == 0:
                    return i + 1
            i += 1
        raise Fail("unbalanced parentheses")

    def stmt_end(i):                                   # index after the ';' ending the statement at depth 0
        d = 0
        while i < n:
            ch = body[i]
            if ch == '"':
                i = body.index('"', i + 1)
            elif ch == "(":
                d += 1
            elif ch == ")":
                d -= 1
            elif ch in "{}" and d == 0:
                raise Fail("brace inside a statement: %r" % body[max(0, i - 60):i + 20])
            elif ch == ";" and d == 0:
                return i + 1
            i += 1
        raise Fail("statement without ';'")

    def node():
        ws()
        if pos[0] >= n:
            return None
        s = body[pos[0]:]
        m = re.match(r"L_([0-9a-f]{8}):;", s)
        if m:
            pos[0] += m.end()
            return ("label", m.group(1))
        if s.startswith("{"):
            pos[0] += 1
            items = []
            while True:
                ws()
                if body[pos[0]] == "}":
                    pos[0] += 1
                    return ("block", items)
                items.append(node())
        if s.startswith("switch ("):                   # a jump table: case K: goto L_x; ... default: ...; return;
            i = pos[0] + 7
            e = paren_end(i)
            cond = body[i + 1:e - 1]
            j = body.index("{", e)
            d, k = 0, j
            while True:
                if body[k] == "{":
                    d += 1
                elif body[k] == "}":
                    d -= 1
                    if d == 0:
                        break
                k += 1
            inner = body[j + 1:k]
            pos[0] = k + 1
            cases = re.findall(r"case (0x[0-9a-f]+u): goto L_([0-9a-f]{8});", inner)
            dm = re.search(r"default: (.*)$", inner, re.S)
            if not dm or len(re.findall(r"\bcase ", inner)) != len(cases):
                raise Fail("switch form: %r" % inner[:200])
            dstmts = [x.strip() for x in dm.group(1).split(";") if x.strip()]
            return ("switch", cond, cases, dstmts)
        if re.match(r"if \(", s):
            i = pos[0] + 3
            e = paren_end(i)
            cond = body[i + 1:e - 1]
            pos[0] = e
            return ("if", cond, node())
        if s.startswith(";"):
            pos[0] += 1
            return ("block", [])
        e = stmt_end(pos[0])
        t = body[pos[0]:e - 1].strip()
        pos[0] = e
        return ("stmt", t)

    out = []
    while True:
        x = node()
        if x is None:
            return out
        out.append(x)


# ------------------------------------------------------------------ clean-value states
# a state: frozenset of clean slots ('f', n) / ('v', n, lane) / ('a', lane); None = unreachable
def meet(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a & b


class Gen:
    def __init__(self, name, body):
        self.name, self.body = name, body
        self.tree = parse(body)
        self.scan_regs()
        self.labels_order = re.findall(r"L_([0-9a-f]{8}):;", body)

    # which registers become locals
    def scan_regs(self):
        b = self.body
        allr = set(int(x) for x in re.findall(r"c->r\[(\d+)\]", b))
        d0 = set(int(x) for x in re.findall(r"c->r\[(\d+)\]\.d\[0\]", b))
        wide = set(int(x) for x in re.findall(r"c->r\[(\d+)\](?!\.d\[0\])", b))
        self.gpr = sorted(d0 - wide)
        self.wide = wide
        fpr_all = set(int(x) for x in re.findall(r"c->fpr\[(\d+)\]", b))
        fpr_u = set(int(x) for x in re.findall(r"c->fpr\[(\d+)\]\.u", b))
        if fpr_all - fpr_u:
            raise Fail("FPR used other than .u: %s" % sorted(fpr_all - fpr_u))
        if "c->acc" in b or "c->hi" in b or "c->lo" in b or "c->sa" in b:
            pass                                       # (left in the context: memory)
        self.fpr = sorted(fpr_u)
        self.fcr = "c->fcr31" in b or "fpu_cmp(c" in b
        vf = set()
        for pat in (r"c->vu0\.vf\[(\d+)\]", r"vu0_lane\(c, (\d+),", r"vu0_vf\(c, (\d+)\)"):
            vf |= set(int(x) for x in re.findall(pat, b))
        for m in re.finditer(r"vu0_fmac\(c, \w+, (\w+), \w+, (\d+), (\w+),", b):
            for g in (m.group(1), m.group(2), m.group(3)):
                if g.isdigit():
                    vf.add(int(g))
        for m in re.finditer(r"vu0_move\(c, \w+, (\d+), (\d+),", b):
            vf |= {int(m.group(1)), int(m.group(2))}
        for m in re.finditer(r"vu0_fill\(c, \w+, (\d+),", b):
            vf.add(int(m.group(1)))
        self.vf = sorted(v for v in vf if 0 < v < 32)
        self.acc = "c->vu0.acc" in b or "VU0_ACC" in b
        self.leaf = True
        self.calls = sorted(set(re.findall(r"\b(fn_[0-9a-f]{8})\(c\)", b)))
        self.other_calls = set()

    # ---- text helpers
    def g(self, n):
        return "r%d_" % n

    def spill(self, t=None):
        """store the locals (t: only those in a touch set) into the context"""
        t = t or ALL
        s = ["c->r[%d].d[0] = r%d_;" % (r, r) for r in self.gpr if t.get("all") or r in t["g"]]
        s += ["c->r[%d] = r%d_;" % (r, r) for r in self.wide if t.get("all") or r in t["g"]]
        s += ["c->fpr[%d].u = f%d_;" % (f, f) for f in self.fpr if t.get("all") or f in t["f"]]
        if self.fcr and (t.get("all") or t["fcr"]):
            s.append("c->fcr31 = fcr_;")
        for v in self.vf:
            if t.get("all") or v in t["v"]:
                s += ["c->vu0.vf[%d].w[%d] = v%d_%d;" % (v, i, v, i) for i in range(4)]
        if self.acc and (t.get("all") or t["a"]):
            s += ["c->vu0.acc.w[%d] = ac_%d;" % (i, i) for i in range(4)]
        return "/*<*/ " + " ".join(s) + " /*>*/" if s else ""

    def reload(self, t=None):
        t = t or ALL
        s = ["r%d_ = c->r[%d].d[0];" % (r, r) for r in self.gpr if t.get("all") or r in t["g"]]
        s += ["r%d_ = c->r[%d];" % (r, r) for r in self.wide if t.get("all") or r in t["g"]]
        s += ["f%d_ = c->fpr[%d].u;" % (f, f) for f in self.fpr if t.get("all") or f in t["f"]]
        if self.fcr and (t.get("all") or t["fcr"]):
            s.append("fcr_ = c->fcr31;")
        for v in self.vf:
            if t.get("all") or v in t["v"]:
                s += ["v%d_%d = c->vu0.vf[%d].w[%d];" % (v, i, v, i) for i in range(4)]
        if self.acc and (t.get("all") or t["a"]):
            s += ["ac_%d = c->vu0.acc.w[%d];" % (i, i) for i in range(4)]
        s.append("nr_ = c->ram; nm_ = c->ram_mask;")
        return "/*<*/ " + " ".join(s) + " /*>*/"

    def decls(self):
        d = ["uint8_t *nr_ = c->ram; uint32_t nm_ = c->ram_mask;"]
        if self.gpr:
            d.append("uint64_t " + ", ".join("r%d_ = c->r[%d].d[0]" % (r, r) for r in self.gpr) + ";")
        if self.wide:
            d.append("R5900Reg128 " + ", ".join("r%d_ = c->r[%d]" % (r, r) for r in self.wide) + ";")
        if self.fpr:
            d.append("uint32_t " + ", ".join("f%d_ = c->fpr[%d].u" % (f, f) for f in self.fpr) + ";")
        if self.fcr:
            d.append("uint32_t fcr_ = c->fcr31;")
        for v in self.vf:
            d.append("uint32_t " + ", ".join("v%d_%d = c->vu0.vf[%d].w[%d]" % (v, i, v, i) for i in range(4)) + ";")
        if self.acc:
            d.append("uint32_t " + ", ".join("ac_%d = c->vu0.acc.w[%d]" % (i, i) for i in range(4)) + ";")
        return d

    def lane(self, n, i):
        """(text, clean) of lane i of VF n / I / Q"""
        n, i = int(n), int(i)
        if n == 0:
            return ("0x3F800000u" if i == 3 else "0u"), True
        if n == 32:
            return "c->vu0.vi[21]", False
        if n == 33:
            return "c->vu0.vi[22]", False
        return "v%d_%d" % (n, i), ("v", n, i) in self.st

    # ---- expression rewriting (st = the state before the expression)
    def expr(self, t):
        st = self.st

        def fclean(n):
            return ("f", int(n)) in st

        t = re.sub(r"\bF\(c->fpr\[(\d+)\]\.u\)",
                   lambda m: ("u2f(f%s_)" if fclean(m.group(1)) else "u2f(ncl(f%s_))") % m.group(1), t)

        def fop(m):
            op, a, b = m.group(1), m.group(2), m.group(3)
            cl = (1 if fclean(a) else 0) | (2 if fclean(b) else 0)
            return "nf_%s(f%s_, f%s_, %d)" % (op, a, b, cl)
        t = re.sub(r"\bfpu_(add|sub|mul|div)\(c->fpr\[(\d+)\]\.u, c->fpr\[(\d+)\]\.u\)", fop, t)
        t = re.sub(r"\bvu0_lane\(c, (\d+), (\d+)\)", lambda m: self.lane(m.group(1), m.group(2))[0], t)
        t = re.sub(r"\bvu0_vf\(c, (\d+)\)",
                   lambda m: "nvf4(%s)" % ", ".join(self.lane(m.group(1), i)[0] for i in range(4)), t)
        t = re.sub(r"c->vu0\.vf\[(\d+)\]\.w\[(\d)\]", lambda m: "v%s_%s" % (m.group(1), m.group(2)), t)
        t = re.sub(r"c->vu0\.acc\.w\[(\d)\]", r"ac_\1", t)
        t = self.gsub(t)
        t = re.sub(r"c->fpr\[(\d+)\]\.u", r"f\1_", t)
        t = t.replace("c->fcr31", "fcr_")
        t = re.sub(r"\brt_(lb|lh|lw|ld|sb|sh|sw|sd|lq|sq|lwl|lwr|ldl|ldr|swl|swr|sdl|sdr)\(c, ", r"NT_\1(", t)
        return t

    def gsub(self, t):
        """the GPRs to their locals: 64-bit ones rN_, 128-bit ones (MMI / QMTC2 users) R5900Reg128 rN_"""
        t = re.sub(r"c->r\[(\d+)\]\.d\[0\]",
                   lambda m: ("r%s_" % m.group(1)) if int(m.group(1)) in self.gpr else "r%s_.d[0]" % m.group(1), t)
        return re.sub(r"c->r\[(\d+)\]", r"r\1_", t)

    def rhs_clean(self, rhs):
        rhs = rhs.strip()
        if re.fullmatch(r"fpu_(add|sub|mul|div|sqrt|rsqrt)\(.*\)", rhs) and rhs.count("fpu_") == 1:
            return True
        m = re.fullmatch(r"c->fpr\[(\d+)\]\.u(?: \^ 0x80000000u| & 0x7fffffffu)?", rhs)
        if m:
            return ("f", int(m.group(1))) in self.st
        if rhs in ("(uint32_t)0ull", "0u", "0"):
            return True
        return False

    # ---- statements
    def call_wrap(self, text, callees):
        """a call: the locals the callee (transitively) may read or write go to the context before it and come back
        after it; those slots are not clean any more"""
        t = {"g": set(), "f": set(), "fcr": False, "v": set(), "a": False, "all": False}
        for x in callees:
            u = TOUCH(x)
            if u.get("all"):
                t = ALL
                break
            t["g"] |= u["g"]; t["f"] |= u["f"]; t["v"] |= u["v"]
            t["fcr"] = t["fcr"] or u["fcr"]; t["a"] = t["a"] or u["a"]
        if t.get("all"):
            self.st = frozenset()
        else:
            self.st = frozenset(x for x in self.st if not ((x[0] == "f" and x[1] in t["f"]) or
                                                          (x[0] == "v" and x[1] in t["v"]) or (x[0] == "a" and t["a"])))
        return "%s %s %s" % (self.spill(t), text, self.reload(t))

    def stmt(self, t):
        """rewrite one statement (no trailing ';'); updates self.st. Returns C text (with ';')."""
        st = self.st
        if st is None:
            st = self.st = frozenset()                 # (unreachable code: emitted as is)
        m = re.fullmatch(r"goto L_([0-9a-f]{8})", t)
        if m:
            lab = m.group(1)
            self.incoming[lab] = meet(self.incoming.get(lab), self.st)
            back = lab in self.seen
            self.st = None
            if back:
                return "NBE(0x%su); goto L_%s;" % (lab, lab)
            return "goto L_%s;" % lab
        if t == "return":
            self.st = None
            return "%s return;" % self.spill()
        m = re.fullmatch(r"fpu_cmp\(c, (.*)\)", t, re.S)
        if m:
            return "fcr_ = (%s) ? (fcr_ | FCR31_C) : (fcr_ & ~FCR31_C);" % self.expr(m.group(1))
        m = re.fullmatch(r"vu0_fmac\(c, (VU0_\w+), (\w+), (0x[0-9a-f]+), (\d+), (\w+), (-?\d+), (\d+), (\d+)\)", t)
        if m:
            return self.fmac(*m.groups())
        m = re.fullmatch(r"vu0_move\(c, (0x[0-9a-f]+), (\d+), (\d+), (\d+), (\d+)\)", t)
        if m:
            return self.move(*m.groups())
        m = re.fullmatch(r"rt_(lq|sq)\(c, (.*), &c->vu0\.vf\[(\d+)\]\)", t, re.S)
        if m:
            op, a, n = m.group(1), self.expr(m.group(2)), int(m.group(3))
            if op == "lq":
                if n == 0:
                    raise Fail("LQC2 into VF00")
                s = set(self.st) - {("v", n, i) for i in range(4)}
                self.st = frozenset(s)
                return "{ R5900Reg128 q_; NT_lq(%s, &q_); %s }" % (
                    a, " ".join("v%d_%d = q_.w[%d];" % (n, i, i) for i in range(4)))
            return "{ R5900Reg128 q_; %s NT_sq(%s, &q_); }" % (
                " ".join("q_.w[%d] = %s;" % (i, self.lane(n, i)[0]) for i in range(4)), a)
        m = re.fullmatch(r"c->vu0\.vf\[(\d+)\] = c->r\[(\d+)\]", t)
        if m:
            n, r = int(m.group(1)), int(m.group(2))
            if n == 0:
                return ";"
            self.st = frozenset(set(self.st) - {("v", n, i) for i in range(4)})
            return self.gsub(" ".join("v%d_%d = c->r[%d].w[%d];" % (n, i, r, i) for i in range(4)))
        m = re.fullmatch(r"c->r\[(\d+)\] = vu0_vf\(c, (\d+)\)", t)
        if m:
            r, n = int(m.group(1)), int(m.group(2))
            return self.gsub(" ".join("c->r[%d].w[%d] = %s;" % (r, i, self.lane(n, i)[0]) for i in range(4)))
        m = re.fullmatch(r"vu0_fill\(c, (0x[0-9a-f]+), (\d+), (\w+)\)", t)
        if m:
            dest, n, v = int(m.group(1), 16), int(m.group(2)), m.group(3)
            if n == 0:
                return ";"
            out, s = [], set(self.st)
            for i in range(4):
                if dest & (8 >> i):
                    out.append("v%d_%d = %s;" % (n, i, v))
                    s.discard(("v", n, i))
            self.st = frozenset(s)
            return " ".join(out) or ";"
        # calls that may read / write the context
        names = set(UNKNOWN_CALL.findall(t))
        calls = [x for x in names if x not in WHITE_C_CALLS and not x.startswith("vu0_") and x not in ACCESSORS]
        if "RC_BACKEDGE" in t:
            raise Fail("unexpected back-edge macro")
        if calls:
            for x in calls:
                if not (x.startswith("fn_") or x in ("rc_dispatch", "rt_vu0_callms", "rt_fatal")):
                    raise Fail("unknown call %s in %r" % (x, t))
                if not x.startswith("fn_"):
                    self.other_calls.add(x)
            return self.call_wrap(self.expr(t) + ";", calls)
        # assignment to a local slot: its clean state
        m = re.match(r"(?:uint32_t |int |uint64_t |int64_t )?(c->fpr\[(\d+)\]\.u|c->vu0\.vf\[(\d+)\]\.w\[(\d)\]|"
                     r"c->vu0\.acc\.w\[(\d)\]) = (.*)$", t, re.S)
        if m and m.group(6).count("=") == 0:
            rhs = m.group(6)
            if m.group(2) is not None:
                slot = ("f", int(m.group(2)))
                clean = self.rhs_clean(rhs)
            elif m.group(3) is not None:
                slot, clean = ("v", int(m.group(3)), int(m.group(4))), False
            else:
                slot, clean = ("a", int(m.group(5))), False
            out = self.expr(t) + ";"
            s = set(self.st)
            s.discard(slot)
            if clean:
                s.add(slot)
            self.st = frozenset(s)
            return out
        for bad in ("vu0_fmac(", "vu0_move(", "vu0_fill(", "fpu_cmp("):
            if bad in t:
                raise Fail("unhandled form %r" % t)
        # any other write to a slot (e.g. inside a declaration list): unclean
        for mm in re.finditer(r"c->fpr\[(\d+)\]\.u = ", t):
            self.st = frozenset(set(self.st) - {("f", int(mm.group(1)))})
        return self.expr(t) + ";"

    def fmac(self, op, d, dest, s, tt, bc, cl, fast):
        dest = int(dest, 16)
        if cl != "0" or fast != "0":
            raise Fail("vu0_fmac with cl/fast set")
        bc = int(bc)
        s_ = int(s)
        if tt == "VU0_IREG":
            tn = 32
        elif tt == "VU0_QREG":
            tn = 33
        else:
            tn = int(tt)
        st = self.st
        parts, outs = [], []
        for i in range(4):
            if not dest & (8 >> i):
                continue
            sx, sc = self.lane(s_, i)
            tx, tc = self.lane(tn, i if bc < 0 else bc)
            if op in ("VU0_MADD", "VU0_MSUB"):
                ax, ac = "ac_%d" % i, ("a", i) in st
            else:
                ax, ac = "0u", True
            clb = (1 if sc else 0) | (2 if tc else 0) | (4 if ac else 0)
            parts.append("t%d_ = nfmac1(%s, %s, %s, %s, %d)" % (i, op, ax, sx, tx, clb))
            outs.append(i)
        if d == "0" or not outs:
            return ";"                                 # (pure lanes, no destination)
        if d == "VU0_ACC":
            dst = ["ac_%d" % i for i in range(4)]
            slots = [("a", i) for i in range(4)]
        else:
            dn = int(d)
            dst = ["v%d_%d" % (dn, i) for i in range(4)]
            slots = [("v", dn, i) for i in range(4)]
        s2 = set(st)
        for i in outs:
            s2.add(slots[i])
        self.st = frozenset(s2)
        return "{ uint32_t %s; %s }" % (", ".join(parts), " ".join("%s = t%d_;" % (dst[i], i) for i in outs))

    def move(self, dest, t, s, rot, ab):
        dest, t, s, rot, ab = int(dest, 16), int(t), int(s), int(rot), int(ab)
        if t == 0:
            return ";"
        st = self.st
        src = []
        for i in range(4):
            x, c = self.lane(s, (i + rot) & 3)
            src.append(("(%s & 0x7FFFFFFFu)" % x if ab else x, c))
        parts, outs = [], []
        s2 = set(st)
        for i in range(4):
            if dest & (8 >> i):
                parts.append("m%d_ = %s" % (i, src[i][0]))
                outs.append(i)
        for i in outs:
            s2.discard(("v", t, i))
            if src[i][1]:
                s2.add(("v", t, i))
        self.st = frozenset(s2)
        return "{ uint32_t %s; %s }" % (", ".join(parts), " ".join("v%d_%d = m%d_;" % (t, i, i) for i in outs))

    # ---- the tree walk (one pass: forward labels meet their gotos, loop heads start with nothing clean)
    def walk(self, nodes):
        out = []
        for x in nodes:
            k = x[0]
            if k == "label":
                lab = x[1]
                self.seen.add(lab)
                if lab in self.back_targets:
                    self.st = frozenset()              # a loop head: nothing assumed clean
                else:
                    st = meet(self.st, self.incoming.get(lab))
                    self.st = frozenset() if st is None else st
                out.append("L_%s:;" % lab)
            elif k == "stmt":
                out.append(self.stmt(x[1]))
            elif k == "block":
                out.append("{ " + " ".join(self.walk(x[1])) + " }")
            elif k == "switch":
                cond = self.expr(x[1])
                s0 = self.st
                parts = []
                for kk, lab in x[2]:
                    self.st = s0
                    parts.append("case %s: %s" % (kk, self.stmt("goto L_" + lab)))
                self.st = s0
                dflt = " ".join(self.stmt(t) for t in x[3])
                self.st = None
                out.append("switch (%s) { %s default: { %s } }" % (cond, " ".join(parts), dflt))
            elif k == "if":
                cond = self.expr(x[1])
                s0 = self.st
                body = self.walk([x[2]])
                s1 = self.st
                self.st = meet(s0, s1)
                out.append("if (%s) { %s }" % (cond, " ".join(body)))
        return out

    def emit(self, nat):
        # loop heads: labels that are targets of a goto after them in text
        self.back_targets = set()
        seen = set()
        for m in re.finditer(r"L_([0-9a-f]{8}):;|goto L_([0-9a-f]{8});", self.body):
            if m.group(1):
                seen.add(m.group(1))
            elif m.group(2) in seen:
                self.back_targets.add(m.group(2))
        self.st, self.incoming, self.seen = frozenset(), {}, set()
        text = self.walk(self.tree)
        body = "\n    ".join(text)
        raw = re.sub(r"/\*<\*/.*?/\*>\*/", "", "\n".join(text))
        for bad in ("c->vu0.vf", "c->vu0.acc", "vu0_lane(", "vu0_fmac(", "vu0_move(", "vu0_vf(", "vu0_fill(",
                    "fpu_cmp(c", "c->fpr", "c->fcr31", "rt_lb(c", "rt_lh(c", "rt_lw(c", "rt_ld(c", "rt_sb(c", "rt_sh(c",
                    "rt_sw(c", "rt_sd(c", "rt_lq(c", "rt_sq(c"):
            if bad in raw:
                i = raw.index(bad)
                raise Fail("left over %r near %r" % (bad, raw[max(0, i - 80):i + 40]))
        if "c->r[" in raw:
            raise Fail("left over GPR near %r" % raw[raw.index("c->r[") - 60:raw.index("c->r[") + 30])
        lines = ["static void %s(R5900Ctx *c)" % nat, "{"]
        lines += ["    " + d for d in self.decls()]
        lines += ["    " + body, "    " + self.spill(), "}"]
        return "\n".join(lines)


PRELUDE = r'''/* GENERATED by tools/ff12_natgen.py (--natx natives) from the user's translation of the game's EE code: it contains
 * code derived from the game; made on the user's machine; local only, never committed or distributed. Regenerate,
 * do not edit. Needs the EE runtime's FPU mode (round toward zero; flush-to-zero on the Vita) and the generated
 * units' flags (-frounding-math -ffp-contract=off). */
#include "main.h"
#include <string.h>

#if defined(__vita__)
#define NAT_FAST 1                                 /* VFP flush-to-zero + round toward zero: results are clean */
#define NAT_FOUT(x) (x)
#else
#define NAT_FAST 0                                 /* (the host: no flush-to-zero, keep the result clamp) */
#define NAT_FOUT(x) f_out(x)
#endif
extern int ff12_nat_on;                            /* --natx (src/ff12_natx.c) */
extern int ff12_nat_phase;                         /* check mode: 1 native (logged), 2 guest */
extern uint32_t ff12_nat_be_n, ff12_nat_where;
void ff12_nat_undo(R5900Ctx *c, uint32_t a, unsigned n);
void ff12_nat_check(R5900Ctx *c, uint32_t addr, int leaf, void (*nat)(R5900Ctx *), void (*guest)(R5900Ctx *));

/* an operand's clamp: the host keeps f_in (= vu0_clamp: exponent 0 -> +-0, 255 -> +-FLT_MAX); the Vita's VFP in
   flush-to-zero already reads a denormal operand as the zero of its sign, so only exponent 255 needs mapping there */
#if defined(__vita__)
static inline uint32_t ncl(uint32_t x) { return (x & 0x7F800000u) == 0x7F800000u ? (x & 0x80000000u) | F_FMAX : x; }
#else
static inline uint32_t ncl(uint32_t x) { return f_in(x); }
#endif
static inline R5900Reg128 nvf4(uint32_t a, uint32_t b, uint32_t c_, uint32_t d)
{
    R5900Reg128 r; r.w[0] = a; r.w[1] = b; r.w[2] = c_; r.w[3] = d; return r;
}
static inline float nfin(uint32_t x, int clean) { return clean ? u2f(x) : u2f(ncl(x)); }
static inline uint32_t nfmac1(int op, uint32_t a, uint32_t s, uint32_t t, unsigned cl)
{
    return vu0_fmac1(op, (cl & 4) ? a : ncl(a), (cl & 1) ? s : ncl(s), (cl & 2) ? t : ncl(t), 7, NAT_FAST);
}
static inline uint32_t nf_add(uint32_t a, uint32_t b, int cl) { return NAT_FOUT(f2u(nfin(a, cl & 1) + nfin(b, cl & 2))); }
static inline uint32_t nf_sub(uint32_t a, uint32_t b, int cl) { return NAT_FOUT(f2u(nfin(a, cl & 1) - nfin(b, cl & 2))); }
static inline uint32_t nf_mul(uint32_t a, uint32_t b, int cl) { return NAT_FOUT(f2u(nfin(a, cl & 1) * nfin(b, cl & 2))); }
static inline uint32_t nf_div(uint32_t a, uint32_t b, int cl) {
    if ((b & 0x7F800000u) == 0) return ((a ^ b) & 0x80000000u) | F_FMAX;
    return NAT_FOUT(f2u(nfin(a, cl & 1) / nfin(b, cl & 2)));
}
#define NPTR(a) (nr_ + ((uint32_t)(a) & nm_))
#define NAL(a, n) __builtin_assume_aligned(NPTR(a), n)
#define NT_lb(a) (*NPTR(a))
#define NT_lh(a) ({ uint16_t v_; memcpy(&v_, NAL(a, 2), 2); v_; })
#define NT_lw(a) ({ uint32_t v_; memcpy(&v_, NAL(a, 4), 4); v_; })
#define NT_ld(a) ({ uint64_t v_; memcpy(&v_, NAL(a, 8), 8); v_; })
#define NT_lq(a, d) memcpy((d), NAL((uint32_t)(a) & ~15u, 16), 16)
#define NT_lwl(a, o) rt_lwl(c, a, o)
#define NT_lwr(a, o) rt_lwr(c, a, o)
#define NT_ldl(a, o) rt_ldl(c, a, o)
#define NT_ldr(a, o) rt_ldr(c, a, o)
'''

STORES = {
    0: r'''#define NLOG(a, n) ((void)0)
#define NBE(a) do { hle_where = (a); if (__builtin_expect(++hle_backedge_count >= RC_BACKEDGE_PERIOD, 0)) { NSPILL; hle_backedge_slow(c); NRELOAD; } } while (0)
''',
    1: r'''#define NLOG(a, n) ff12_nat_undo(c, (uint32_t)(a), n)
#define NBE(a) do { ff12_nat_where = (a); ff12_nat_be_n++; } while (0)
''',
}
STORE_DEFS = r'''#define NT_sb(a, v) do { uint32_t a_ = (uint32_t)(a); NLOG(a_, 1); *NPTR(a_) = (uint8_t)(v); } while (0)
#define NT_sh(a, v) do { uint32_t a_ = (uint32_t)(a); uint16_t v_ = (uint16_t)(v); NLOG(a_, 2); memcpy(NAL(a_, 2), &v_, 2); } while (0)
#define NT_sw(a, v) do { uint32_t a_ = (uint32_t)(a); uint32_t v_ = (uint32_t)(v); NLOG(a_, 4); memcpy(NAL(a_, 4), &v_, 4); } while (0)
#define NT_sd(a, v) do { uint32_t a_ = (uint32_t)(a); uint64_t v_ = (uint64_t)(v); NLOG(a_, 8); memcpy(NAL(a_, 8), &v_, 8); } while (0)
#define NT_sq(a, s) do { uint32_t a_ = (uint32_t)(a) & ~15u; NLOG(a_, 16); memcpy(NAL(a_, 16), (s), 16); } while (0)
#define NT_swl(a, v) do { uint32_t a_ = (uint32_t)(a); NLOG(a_ & ~3u, 4); rt_swl(c, a_, v); } while (0)
#define NT_swr(a, v) do { uint32_t a_ = (uint32_t)(a); NLOG(a_ & ~3u, 4); rt_swr(c, a_, v); } while (0)
#define NT_sdl(a, v) do { uint32_t a_ = (uint32_t)(a); NLOG(a_ & ~7u, 8); rt_sdl(c, a_, v); } while (0)
#define NT_sdr(a, v) do { uint32_t a_ = (uint32_t)(a); NLOG(a_ & ~7u, 8); rt_sdr(c, a_, v); } while (0)
'''


ALL = {"all": True}
_SRC = {}
_TOUCH = {}


def TOUCH(name):
    """what a call may read or write of the register context: {"g": GPRs, "f": FPRs, "fcr", "v": VFs, "a": ACC} or ALL
    (a function reached through the call graph of the translation; rc_dispatch / unknown calls: ALL)"""
    if name == "rt_vu0_callms":
        return {"g": set(), "f": set(), "fcr": False, "v": set(range(1, 32)), "a": True, "all": False}
    if name in _TOUCH:
        return _TOUCH[name] if _TOUCH[name] is not None else ALL   # (None: in progress - a cycle)
    if name not in _SRC:
        return ALL
    _TOUCH[name] = None
    b = _SRC[name]
    t = {"g": set(int(x) for x in re.findall(r"c->r\[(\d+)\]", b)),
         "f": set(int(x) for x in re.findall(r"c->fpr\[(\d+)\]", b)),
         "fcr": "c->fcr31" in b or "fpu_cmp(c" in b or "c->acc" in b,
         "v": set(), "a": "c->vu0.acc" in b or "VU0_ACC" in b, "all": False}
    if "c->acc" in b:
        t["f"] |= set(range(32))
    for pat in (r"c->vu0\.vf\[(\d+)\]", r"vu0_lane\(c, (\d+),", r"vu0_vf\(c, (\d+)\)", r"vu0_fill\(c, \w+, (\d+),"):
        t["v"] |= set(int(x) for x in re.findall(pat, b))
    for m in re.finditer(r"vu0_fmac\(c, \w+, (\w+), \w+, (\d+), (\w+),", b):
        t["v"] |= {int(g) for g in m.groups() if g.isdigit()}
    for m in re.finditer(r"vu0_move\(c, \w+, (\d+), (\d+),", b):
        t["v"] |= {int(m.group(1)), int(m.group(2))}
    res = t
    for x in set(UNKNOWN_CALL.findall(b)):
        if x in WHITE_C_CALLS or x.startswith("vu0_") or x in ACCESSORS:
            continue
        if x.startswith("fn_") or x == "rt_vu0_callms":
            u = TOUCH(x)
            if u.get("all"):
                res = ALL
                break
            t["g"] |= u["g"]; t["f"] |= u["f"]; t["v"] |= u["v"]
            t["fcr"] = t["fcr"] or u["fcr"]; t["a"] = t["a"] or u["a"]
        else:
            res = ALL                                  # (rc_dispatch, syscalls, rt_fatal, hooks ...)
            break
    for x in set(re.findall(r"\b(fn_[0-9a-f]{8})\(c\)", b)) - set(UNKNOWN_CALL.findall(b)):
        pass
    _TOUCH[name] = res
    return res


def load_funcs(tdir):
    src = {}
    for f in sorted(os.listdir(tdir)):
        if not f.endswith(".c"):
            continue
        t = open(os.path.join(tdir, f), encoding="ascii", errors="replace").read()
        for m in re.finditer(r"^void (fn_[0-9a-f]{8})\(R5900Ctx \*c\)\n\{\n(.*?)^\}", t, re.S | re.M):
            src[m.group(1)] = m.group(2)
    return src


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    tdir, out = sys.argv[1], sys.argv[2]
    names = []
    for a in sys.argv[3:]:
        a = a.strip()
        names.append(a if a.startswith("fn_") else "fn_" + a.lower())
    src = load_funcs(tdir)
    _SRC.update(src)
    hooked = set()
    hd = os.environ.get("NATGEN_HOOKS")                # hooks.def: hooked functions run HLE code (ALL)
    if hd and os.path.exists(hd):
        hooked = {"fn_" + a for a in re.findall(r"^\s*(?:HOOK|TRACE)\(\s*([0-9a-f]{8})", open(hd).read(), re.M)}
    for h in hooked:
        _TOUCH[h] = ALL
    ts = os.environ.get("NATGEN_TRAPSET")              # trapset.txt: functions with trapping accessors (rtx_*)
    trap = set(open(ts).read().split()) if ts and os.path.exists(ts) else set()
    for n in names:
        if n in hooked or n in trap:
            raise SystemExit("%s: %s - not a native" % (n, "hooked" if n in hooked else "in the trap set (hardware accesses)"))
    natset = set(names)
    gens = {}
    for n in names:
        if n not in src:
            raise SystemExit("%s: not in the translation" % n)
        try:
            gens[n] = Gen(n, src[n])
        except Fail as e:
            raise SystemExit("%s: %s" % (n, e))
    parts = [PRELUDE]
    for variant in (0, 1):
        parts.append("/* ---- variant %d: %s */" % (variant, "natives" if variant == 0 else "check (stores logged, safe points counted)"))
        parts.append(STORES[variant] + STORE_DEFS)
        for n in names:
            gd = gens[n]
            gd.other_calls = set()
            try:
                body = gd.emit(("nat_" if variant == 0 else "natc_") + n[3:])
            except Fail as e:
                raise SystemExit("%s: %s" % (n, e))
            parts.append("#define NSPILL do { %s } while (0)\n#define NRELOAD do { %s } while (0)" % (gd.spill(), gd.reload()))
            parts.append(body)
            parts.append("#undef NSPILL\n#undef NRELOAD")
        parts.append("#undef NLOG\n#undef NBE\n#undef NT_sb\n#undef NT_sh\n#undef NT_sw\n#undef NT_sd\n#undef NT_sq\n"
                     "#undef NT_swl\n#undef NT_swr\n#undef NT_sdl\n#undef NT_sdr")
    # checkable: every callee (transitively) a native, no rc_dispatch
    def checkable(n, seen=()):
        g = gens[n]
        if g.other_calls & {"rc_dispatch", "rt_fatal"}:
            return False
        return all(x in natset and (x in seen or checkable(x, seen + (n,))) for x in g.calls)
    parts.append("/* ---- the natives (prepare_gen --native: fn_<addr> calls y_nat_<addr>; the original is fn_<addr>__ynguest) */")
    for n in names:
        a = n[3:]
        parts.append("void %s__ynguest(R5900Ctx *c);" % n)
        parts.append("void y_nat_%s(R5900Ctx *c)\n{\n"
                     "    if (__builtin_expect(ff12_nat_phase != 0, 0)) {   /* (inside a check) */\n"
                     "        if (ff12_nat_phase == 1) natc_%s(c); else %s__ynguest(c);\n        return;\n    }\n"
                     "    if (ff12_nat_on == 1) { nat_%s(c); return; }\n"
                     "    if (ff12_nat_on >= 2) { ff12_nat_check(c, 0x%su, %d, natc_%s, %s__ynguest); return; }\n"
                     "    %s__ynguest(c);\n}" % (a, a, n, a, a, 1 if checkable(n) else 0, a, n, n))
    text = "\n".join(parts) + "\n"
    if not os.path.exists(out) or open(out).read() != text:
        open(out, "w", newline="\n").write(text)
    for n in names:
        g = gens[n]
        print("%s: %d GPR, %d FPR, %d VF%s%s, calls %s%s, check %s" % (
            n, len(g.gpr), len(g.fpr), len(g.vf), ", ACC" if g.acc else "", ", FCR31" if g.fcr else "",
            ",".join(g.calls) or "-", (" + " + ",".join(sorted(g.other_calls))) if g.other_calls else "",
            "yes" if checkable(n) else "no"))


if __name__ == "__main__":
    main()
