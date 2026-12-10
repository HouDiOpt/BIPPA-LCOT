"""Tables of Section 5 of the LCOT paper and of results/detailed_results.pdf, using the BADMM paper’s table format (hou2026otbadmm).

Usage: python3 -I make_lcot_tables.py comparators_classes_BD.json bippa_classes_BD.json OUTDIR [comparators_class_A.json bippa_class_A.json]

With the two optional class-A files, the main tables tab_cpu/tab_gpu start with the class A rows (A1, A2).

Writes OUTDIR/tab_cpu.tex and tab_gpu.tex (main tables: ours and the fastest member of each method class),
OUTDIR/tab_all.tex (per-method time, residual and peak memory by platform) and
OUTDIR/tab_screen.tex (screening of the candidates, methods x problem and tier).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcot_data import fail_member, fail_eta, fail_mem  # noqa: E402
from lcot_data import (CLASSES, NAMES, PROBLEMS, SIZES, TIERS, TOL, cells, fail_label,  # noqa: E402
                       load_ours, load_status, mem, methods, ours, pick, sci, tm)

OTNUM = r'\providecommand{\otnum}[3]{\mbox{#1e\makebox[0.65em][c]{\ensuremath{#2}}#3}}'
SCREEN_NAMES = dict(NAMES, gurobi_pdhg='Gurobi-PDHG', highs_hipo='HiGHS-HiPO', highs_pdlp='HiGHS-PDLP',
                    hpr_cpu='HPR-LP', gurobi_pdhg_gpu='Gurobi-PDHG', cuopt_bar='cuOpt-Bar',
                    highs_gpu_pdlp='HiGHS-PDLP', dykstra='Dykstra', dykstra_stab='Dykstra-stab',
                    benamou='Entropic', gurobi_bar_nox='Gurobi-Bar (no crossover)',
                    cplex_bar_nox='CPLEX-Bar (no crossover)', mosek_ipm_nox='MOSEK-IPM (no crossover)')


def ours_cells(r, plat):
    """Time, eta_max and memory of our record."""
    st = r['status']
    if st == 'accurate':
        return [tm(r['time']), sci(r['eta_max']), mem(r, plat)]
    return [fail_label([r]), fail_eta(r), fail_mem(r, plat)]


def class_cells(recs):
    """Time and eta_max of the fastest member of a class."""
    r = pick(recs)
    if r is not None:
        return [tm(r['time']), sci(r['eta_max'])]
    lab = fail_label(recs)
    return [lab or r'\textendash', fail_eta(fail_member(recs))]


def with_mem(base, recs, plat):
    """Class cells followed by the peak memory of the member shown."""
    c = base(recs)
    r = pick(recs)
    return c + [mem(r, plat) if r is not None else fail_mem(fail_member(recs), plat)]


def speedup(o, comps):
    """Time of the fastest accurate compared method over ours (accurate runs only)."""
    if o['status'] != 'accurate':
        return r'\textendash'
    acc = [c['time'] for c in comps if c.get('status') == 'accurate']
    if acc:
        return rf'\textbf{{{min(acc) / o["time"]:.0f}}}'
    if any(c.get('status') == 'TL' for c in comps):   # Lower bound once any compared method reaches the time limit
        return rf'\textbf{{$>${math.floor(3600.0 / o["time"])}}}'   # lower bound: rounded down
    return r'\textendash'


# main CPU table: network simplex joins the simplex column, cost scaling and iEPPA only in the appendix
MAIN_CPU = [('Simplex', ['gurobi_ds', 'cplex_ds', 'lemon_net', 'cplex_net']),
            ('Interior point', ['gurobi_bar', 'cplex_bar', 'mosek_ipm']),
            ('First-order', ['gurobi_pdhg'])]


# class A rows: data from the class-A files of make_lcot_ot_tables.py, same columns and rules;
# SqSN is reported only in the appendix; BADMM (hou2026otbadmm) is compared separately in tab:ot-badmm
OT_CLASSES = {'cpu': {'Simplex': ['gurobi_ds', 'cplex_net', 'lemon_net', 'pot_emd'], 'Interior point': ['gurobi_bar'],
                      'First-order': ['gurobi_pdhg']},
              'gpu': ['hprc', 'pdot', 'gurobi_pdhg_gpu']}


def plain(cells_):
    """Our cells of the class-A module without bold face (only the speed-up is bold in the main tables)."""
    return [c.replace(r'\textbf{', '{') for c in cells_]


def ot_rows_cpu(ot, cls, tier):
    if ot is None:
        return []
    mod, sto, oio = ot
    rows = []
    for p, f in mod.OT_PROBLEMS:
        o = oio.get(('cpu', f, 4096, tier))
        row = [p] + plain(mod.ours_cells(o, 'cpu'))
        comps = []
        for c, _ in cls:
            rc = [mod.get(sto, m, f, 4096, tier, 'cpu') for m in OT_CLASSES['cpu'][c]]
            comps += rc
            row += with_mem(mod.class_cells, rc, 'cpu')
        row.append(speedup(o, comps))
        rows.append(' & '.join(row) + r' \\')
    return rows


def ot_rows_gpu(ot, tier):
    if ot is None:
        return []
    mod, sto, oio = ot
    rows = []
    for p, f in mod.OT_PROBLEMS:
        row = [p]
        for n in SIZES['gpu']:
            o = oio.get(('gpu', f, n, tier))
            rg = [mod.get(sto, m, f, n, tier, 'gpu') for m in OT_CLASSES['gpu']]
            row += plain(mod.ours_cells(o, 'gpu')) + with_mem(mod.class_cells, rg, 'gpu') + [speedup(o, rg)]  # GPU speed-up: GPU methods only
        rows.append(' & '.join(row) + r' \\')
    return rows


def main_cpu(st, oi, ot=None):
    cls = MAIN_CPU
    ncol = 5 + 3 * len(cls)
    out = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
           r'\caption{CPU results' + (' on classes B--D' if ot is None else '') + r', $m=n=4096$.}\label{tab:cpu}', r'\begin{footnotesize}',
           r'\setlength{\tabcolsep}{3.6pt}', r'\begin{tabular}{l' + 'r' * (ncol - 1) + '}', r'\toprule',
           '& \\multicolumn{3}{c}{Ours} & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{c}}}' for c, _ in cls) + r' & \\',
           ''.join(rf'\cmidrule(lr){{{a}-{a + w - 1}}}' for a, w in [(2, 3)] + [(5 + 3 * k, 3) for k in range(len(cls))]),
           'Prob. & Time & $\\eta_{\\max}$ & Mem' + ' & Time & $\\eta_{\\max}$ & Mem' * len(cls) + r' & Faster \\', r'\midrule']
    for tier in TIERS:
        out.append(rf'\multicolumn{{{ncol}}}{{l}}{{Tier {tier} (${{\rm tol}}={TOL[tier]}$)}} \\')
        out += ot_rows_cpu(ot, cls, tier)
        for p, f in PROBLEMS:
            o = ours(oi, 'cpu', f, 4096, tier)
            row = [p] + ours_cells(o, 'cpu')
            comps = []
            for _, mem_ in cls:
                ms = [m for m in mem_ if m in methods('cpu', f)]
                rc = cells(st, 'cpu', f, 4096, tier, ms) if ms else []
                comps += rc
                row += with_mem(class_cells, rc, 'cpu') if ms else [r'\textendash'] * 3
            row.append(speedup(o, comps))
            out.append(' & '.join(row) + r' \\')
        out.append(r'\midrule' if tier == 'M' else r'\bottomrule')
    out += [r'\end{tabular}', r'\end{footnotesize}', r'\end{threeparttable}', r'\end{table}']
    return out


def main_gpu(st, oi, ot=None):
    out = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
           r'\caption{GPU results' + (' on classes B--D' if ot is None else '') + r', $m=n\in\{4096,16384\}$.}\label{tab:gpu}', r'\begin{footnotesize}',
           r'\setlength{\tabcolsep}{2.6pt}', r'\begin{tabular}{lrrrrrrrrrrrrrr}', r'\toprule',
           r'& \multicolumn{7}{c}{$n=4096$} & \multicolumn{7}{c}{$n=16384$} \\',
           r'\cmidrule(lr){2-8}\cmidrule(lr){9-15}',
           r'& \multicolumn{3}{c}{Ours} & \multicolumn{3}{c}{First-order} & & \multicolumn{3}{c}{Ours} & \multicolumn{3}{c}{First-order} & \\',
           r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){9-11}\cmidrule(lr){12-14}',
           r'Prob. & Time & $\eta_{\max}$ & Mem & Time & $\eta_{\max}$ & Mem & Faster & Time & $\eta_{\max}$ & Mem & Time & $\eta_{\max}$ & Mem & Faster \\',
           r'\midrule']
    fo = CLASSES['gpu'][0][1]
    for tier in TIERS:
        out.append(rf'\multicolumn{{15}}{{l}}{{Tier {tier} (${{\rm tol}}={TOL[tier]}$)}} \\')
        out += ot_rows_gpu(ot, tier)
        for p, f in PROBLEMS:
            row = [p]
            for n in SIZES['gpu']:
                o = ours(oi, 'gpu', f, n, tier)
                rg = cells(st, 'gpu', f, n, tier, fo)
                row += ours_cells(o, 'gpu') + with_mem(class_cells, rg, 'gpu') + [speedup(o, rg)]  # GPU speed-up: GPU methods only
            out.append(' & '.join(row) + r' \\')
        out.append(r'\midrule' if tier == 'M' else r'\bottomrule')
    out += [r'\end{tabular}', r'\end{footnotesize}', r'\end{threeparttable}', r'\end{table}']
    return out


# columns of the wide appendix tables; a tuple of methods is one merged column (fastest member, class A only)
NETWORK = ('lemon_net', 'cplex_net', 'lemon_cs', 'ieppa')
WIDE = {'cpu': [('Gurobi-Bar', ('gurobi_bar',)), ('CPLEX-Bar', ('cplex_bar',)), ('MOSEK-IPM', ('mosek_ipm',)),
                ('Gurobi-DS', ('gurobi_ds',)), ('CPLEX-DS', ('cplex_ds',)), ('Net/iEPPA', NETWORK),
                ('Gurobi-PDHG', ('gurobi_pdhg',))],
        'gpu': [('HPR-LP', ('hprc',)), ('cuPDLPx', ('cupdlpx',)), ('cuOpt-PDLP', ('cuopt_pdlp',))]}


def cell(recs):
    """Format the fastest accurate result, or the reported status."""
    if not recs:
        return r'\textendash', None
    r = pick(recs)
    if r is not None:
        return tm(r['time']), r['time']
    return fail_label(recs), None


def bold_row(items):
    """Bold the fastest accurate time of a row (ties by the printed value)."""
    acc = [t for _, t in items if t is not None]
    best = tm(min(acc)) if acc else None
    return [rf'\textbf{{{x}}}' if t is not None and tm(t) == best else x for x, t in items]


def stack(name):
    """Two-line column header, split after the first hyphen or slash."""
    k = min([i for i in (name.find('-'), name.find('/')) if i >= 0], default=-1)
    if k < 0:
        return name
    return r'\begin{tabular}[b]{@{}c@{}}' + name[:k + 1] + r'\\' + name[k + 1:] + r'\end{tabular}'


def all_tables(st, oi):
    """Appendix: one full-width long table per platform, every method with Time, eta_max and Mem."""
    from lcot_data import long_table
    out = []
    for plat in ('cpu', 'gpu'):
        ms_all = [m for _, ms in WIDE[plat] for m in ms]
        groups = []
        for p, f in PROBLEMS:
            for n in SIZES[plat]:
                rows = [(r'\ours{}', {t: ours(oi, plat, f, n, t) for t in TIERS})]
                for m in ms_all:
                    if m not in methods(plat, f):
                        continue
                    rows.append((NAMES[m], {t: st.get((m, f, n, t, plat)) for t in TIERS}))
                groups.append((p, n, rows))
        cap = rf'{plat.upper()} results of all methods, classes B--D' + (r', $m=n=4096$.' if len(SIZES[plat]) == 1 else '.')
        out += long_table(cap, f'tab:all-{plat}', plat, groups, len(SIZES[plat]) > 1)
    return out


def screen_table(path):
    """Screening cells (stage 'screening') on B1, C1 and D2 (benchmark S1, S3, S6) at n=4096: methods x (problem, tier), per platform."""
    import json
    res = json.load(open(path))['results'].values()
    scr = [c for c in res if c['stage'] == 'screening' and c['n'] == 4096 and not c['method'].startswith('ours')]
    # tier-M runs without crossover are stored as '<method>_nox'; they belong to the row of <method>
    scr = [dict(c, method=c['method'][:-4]) if c['method'].endswith('_nox') else c for c in scr]
    # simplex methods: tier M shows the tier-H cell (lcot_data.SIMPLEX)
    from lcot_data import SIMPLEX, record_read
    high = [c for c in scr if c['tier'] == 'H' and c['method'] in SIMPLEX]
    keys = {(c['method'], c['family'], c['platform']) for c in high}
    scr = [c for c in scr if c['tier'] == 'H' or (c['method'], c['family'], c['platform']) not in keys]
    scr.extend(dict(c, tier='M') for c in high)
    for c in scr:
        record_read(path, c['id'])
    fams = [(p, f) for p, f in PROBLEMS if any(c['family'] == f for c in scr)]
    keys = [(p, f, t) for p, f in fams for t in TIERS]
    ncol = 1 + len(keys)
    head = [' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{p}}}' for p, _ in fams) + r' \\',
            ''.join(rf'\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}' for k in range(len(fams))),
            'Method & ' + ' & '.join(t for _, _, t in keys) + r' \\']
    body = []
    for plat in ('cpu', 'gpu'):
        ms = sorted({c['method'] for c in scr if c['platform'] == plat},
                    key=lambda m: SCREEN_NAMES.get(m, m).lower())
        grid = {m: [cell([c for c in scr if c['method'] == m and c['platform'] == plat and c['family'] == f
                          and c['tier'] == t]) for _, f, t in keys] for m in ms}
        best = []
        for k in range(len(keys)):
            acc = [grid[m][k][1] for m in ms if grid[m][k][1] is not None]
            best.append(tm(min(acc)) if acc else None)
        body += [r'\midrule' if plat == 'gpu' else '', rf'\multicolumn{{{ncol}}}{{l}}{{{plat.upper()}}} \\']
        for m in ms:
            row = [rf'\textbf{{{x}}}' if t is not None and tm(t) == best[k] else x
                   for k, (x, t) in enumerate(grid[m][:])]
            body.append(SCREEN_NAMES.get(m, m) + ' & ' + ' & '.join(row) + r' \\')
    return [r'\begin{table}[H]', r'\centering',
            r'\caption{Screening times (s), classes B--D, $m=n=4096$.}\label{tab:screen}',
            r'\begin{scriptsize}', r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{l' + 'r' * len(keys) + '}',
            r'\toprule'] + head + [r'\midrule'] + [b for b in body if b] + \
           [r'\bottomrule', r'\end{tabular}', r'\end{scriptsize}', r'\end{table}', '']


def main():
    status, ours_path, outdir = sys.argv[1:4]
    st = load_status(status)
    oi = load_ours(ours_path)
    ot = None
    if len(sys.argv) > 5:      # class A rows: comparators_class_A.json bippa_class_A.json (make_lcot_ot_tables.py data)
        import make_lcot_ot_tables as mod
        ot = (mod, mod.load(sys.argv[4]), mod.load_ours(sys.argv[5]))
    os.makedirs(outdir, exist_ok=True)
    stamp = [f'% generated by make_lcot_tables.py from {os.path.basename(status)} and '
             f'{os.path.basename(ours_path)}', OTNUM]
    if ot is not None:
        stamp[0] += f' + class A from {os.path.basename(sys.argv[4])} and {os.path.basename(sys.argv[5])}'
    for name, lines in (('tab_cpu.tex', main_cpu(st, oi, ot)), ('tab_gpu.tex', main_gpu(st, oi, ot)),
                        ('tab_all.tex', all_tables(st, oi)), ('tab_screen.tex', screen_table(status))):
        open(os.path.join(outdir, name), 'w').write('\n'.join(stamp + lines) + '\n')
    miss = [(pl, PAPER_NAME, n, t) for pl in ('cpu', 'gpu') for PAPER_NAME, f in PROBLEMS for n in SIZES[pl]
            for t in TIERS if ours(oi, pl, f, n, t)['status'] in ('pending', 'running')]
    print(f'written to {outdir}; our cells missing: {len(miss)}', *miss[:12], sep='\n  ')


if __name__ == '__main__':
    main()
