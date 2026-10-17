import re, sys
# cumulative PROF summaries in a run.log -> per-zone time between two real times
log = open(sys.argv[1], encoding='utf-8', errors='replace').read().splitlines()
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
snaps = []
cur = None
for l in log:
    m = re.match(r'PROF ==== boot phase: ([\d.]+) s real', l)
    if m:
        cur = {'t': float(m.group(1))}
        snaps.append(cur)
        continue
    if cur is None:
        continue
    m = re.match(r'PROF boot(?:, by self time \(ms total\)| \(cont\.\)): (.*)', l)
    if m:
        for z, v in re.findall(r'([\w.() ,]+?) ([\d.]+)(?:, |$)', m.group(1)):
            cur[z.strip()] = float(v)
    m = re.match(r'PROF\s+(\S+)\s+1/\d+\s+calls ([\d.]+), ([\d.]+) us/call .*~([\d.]+) ms total', l)
    if m:
        cur['~' + m.group(1)] = float(m.group(4))
        cur['#' + m.group(1)] = float(m.group(2))
a = min(snaps, key=lambda s: abs(s['t'] - t0))
b = min(snaps, key=lambda s: abs(s['t'] - t1))
dt = (b['t'] - a['t']) * 1000
print('from %.1f to %.1f s: %.0f ms' % (a['t'], b['t'], dt))
rows = sorted(((b[k] - a.get(k, 0), k) for k in b if k != 't'), reverse=True)
for d, k in rows:
    if d > dt * 0.005:
        print('%-28s %10.0f  %5.1f%%' % (k, d, 100 * d / dt))
