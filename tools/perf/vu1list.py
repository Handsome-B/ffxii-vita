"""List a VU1 micro program from an image: vu1list.py <image.bin> <first index hex> [<count>] (PYTHONPATH = PS2RC).
The lower memory ops get their operands (the translator's text() leaves them out)."""
import sys

from ps2rc.vu.micro_gen_isa import decode_program, text

XYZW = "xyzw"


def dest(d):
    return "".join(c for i, c in enumerate(XYZW) if d & (8 >> i))


def lower(lo):
    n = lo.name
    if n in ("LQ", "SQ"):
        if n == "LQ":
            return "lq.%s vf%02d, %d(vi%02d)" % (dest(lo.dest), lo.ft, lo.imm, lo.is_)
        return "sq.%s vf%02d, %d(vi%02d)" % (dest(lo.dest), lo.fs, lo.imm, lo.it)
    if n in ("LQI", "LQD"):
        return "%s.%s vf%02d, (vi%02d%s)" % (n.lower(), dest(lo.dest), lo.ft, lo.is_, "++" if n == "LQI" else "--")
    if n in ("SQI", "SQD"):
        return "%s.%s vf%02d, (vi%02d%s)" % (n.lower(), dest(lo.dest), lo.fs, lo.it, "++" if n == "SQI" else "--")
    if n in ("ILW", "ISW"):
        return "%s.%s vi%02d, %d(vi%02d)" % (n.lower(), dest(lo.dest), lo.it, lo.imm, lo.is_)
    if n in ("ILWR", "ISWR"):
        return "%s.%s vi%02d, (vi%02d)" % (n.lower(), dest(lo.dest), lo.it, lo.is_)
    if n == "XGKICK":
        return "xgkick vi%02d" % lo.is_
    if n == "MTIR":
        return "mtir vi%02d, vf%02d%s" % (lo.it, lo.fs, XYZW[lo.fsf])
    if n == "MFIR":
        return "mfir.%s vf%02d, vi%02d" % (dest(lo.dest), lo.ft, lo.is_)
    if n == "XTOP":
        return "xtop vi%02d" % lo.it
    if n == "XITOP":
        return "xitop vi%02d" % lo.it
    if n == "MOVE":
        return "move.%s vf%02d, vf%02d" % (dest(lo.dest), lo.ft, lo.fs)
    if n == "MR32":
        return "mr32.%s vf%02d, vf%02d" % (dest(lo.dest), lo.ft, lo.fs)
    if n == "JR":
        return "jr vi%02d" % lo.is_
    if n == "JALR":
        return "jalr vi%02d, vi%02d" % (lo.it, lo.is_)
    return None


code = open(sys.argv[1], 'rb').read()
prog = decode_program(code)
start = int(sys.argv[2], 16)
count = int(sys.argv[3]) if len(sys.argv) > 3 else 400
for i in range(start, min(start + count, len(prog))):
    m = prog[i]
    t = text(m)
    if m.lo is not None:
        l = lower(m.lo)
        if l is not None:
            up = t.split("  ")[0] if "  " in t else t
            t = "%-36s %s" % (up.split(": ", 1)[-1].strip(), l)
            t = "%03x: %s" % (i, t)
    print(t if t.startswith("%03x" % i) else "%03x: %s" % (i, t))
    if m.ebit:
        print("     ---- E bit (the next instruction is the last) ----")
