"""Tables of class A (plain OT, DOTmark) of the LCOT paper, in the format of make_lcot_tables.py.

Usage: python3 -I make_lcot_ot_tables.py comparators_class_A.json bippa_class_A.json OUTDIR grid_methods.json

grid_methods.json: records of the grid group {'results': [...]}, each with method in
{'bippa2d', 'badmm2d', 'hot', 'halo', 'hello'}, platform, family, n, tier, status, time, eta_max and the peak memory
keys of the other records. The grid table tab:ot-grid is written
to OUTDIR/tab_ot_grid.tex.

Writes OUTDIR/tab_ot_badmm.tex (main text, tab:ot-badmm: BIPP vs BADMM and BIPP-2D vs BADMM-2D), OUTDIR/tab_ot_grid.tex
(appendix, tab:ot-grid) and OUTDIR/tab_ot_all.tex (all kept methods tab:ot-all-cpu, tab:ot-all-gpu and the screening tab:ot-screen).

Tier M uses crossover-off results where applicable.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcot_data import OT_PROBLEMS, TIERS, TOL, fail_label, mem, pick, sci, tm  # noqa: E402
from lcot_data import RecordIndex, fail_member, fail_eta, fail_mem  # noqa: E402

OTNUM = r'\providecommand{\otnum}[3]{\mbox{#1e\makebox[0.65em][c]{\ensuremath{#2}}#3}}'
LS = [64, 128]
NAMES = {'gurobi_bar': 'Gurobi-Bar', 'gurobi_ds': 'Gurobi-DS', 'cplex_net': 'CPLEX-Net', 'lemon_net': 'LEMON-Net',
         'pot_emd': 'POT-EMD', 'badmm_ot_cpu': 'BADMM', 'sqsn': 'SqSN', 'badmm_ot_gpu': 'BADMM', 'hprc': 'HPR-LP',
         'pdot': 'PDOT', 'gurobi_pdhg_gpu': 'Gurobi-PDHG',
         # screening candidates
         'cplex_bar': 'CPLEX-Bar', 'cplex_ds': 'CPLEX-DS', 'mosek_ipm': 'MOSEK-IPM', 'gurobi_pdhg': 'Gurobi-PDHG',
         'highs_hipo': 'HiGHS-HiPO', 'hpr_cpu': 'HPR-LP', 'ortools_pdlp': 'PDLP', 'cupdlpx': 'cuPDLPx',
         'cuopt_pdlp': 'cuOpt-PDLP', 'cuopt_bar': 'cuOpt-Bar'}
NOX = ('gurobi_bar', 'cplex_bar', 'mosek_ipm', 'gurobi_pdhg', 'gurobi_pdhg_gpu')
WIDE = {'cpu': ['gurobi_bar', 'gurobi_ds', 'cplex_net', 'lemon_net', 'pot_emd', 'badmm_ot_cpu', 'sqsn'],
        'gpu': ['badmm_ot_gpu', 'hprc', 'pdot', 'gurobi_pdhg_gpu']}


def load(path):
    """(method, family, n, tier, platform) -> cell; tier M of an interior-point method uses its _nox cell."""
    out = {}
    for c in json.load(open(path))['results'].values():
        m = c['method']
        if m.endswith('_nox'):
            if c['tier'] != 'M':
                continue
            m = m[:-4]
        elif m in NOX and c['tier'] == 'M':
            continue
        if c['status'] == 'failed_error' and 'NotRun("memory' in str(c.get('error', '')):
            c = dict(c, status='ML')   # pre-launch memory guard: the estimate exceeds the memory limit
        key = (m, c['family'], c['n'], c['tier'], c['platform'])
        if key not in out or c['stage'] == 'screening':
            out[key] = dict(c, method=m)
    from lcot_data import simplex_h
    return RecordIndex(path, simplex_h(out))


def get(st, m, f, n, t, plat):
    """Return the selected record for a table cell."""
    return st.get((m, f, n, t, plat))


def load_ours(path):
    return RecordIndex(path, {(r['platform'], r['family'], r['n'], r['tier']): r
                              for r in json.load(open(path))['results']})


def size(f, L):
    return L * L


def ours_cells(r, plat):
    if r['status'] == 'accurate':
        return [rf'\textbf{{{tm(r["time"])}}}', sci(r['eta_max']), mem(r, plat)]
    return [fail_label([r]), fail_eta(r), fail_mem(r, plat)]


def class_cells(recs):
    r = pick(recs)
    if r is not None:
        return [tm(r['time']), sci(r['eta_max'])]
    return [fail_label(recs), fail_eta(fail_member(recs))]


def tier_row(ncol, tier):
    return rf'\multicolumn{{{ncol}}}{{l}}{{Tier {tier} (${{\rm tol}}={TOL[tier]}$)}} \\'


GRID = {'cpu': ['bippa2d', 'badmm2d', 'hot'], 'gpu': ['bippa2d', 'badmm2d', 'hot', 'halo', 'hello']}
GRID_NAMES = {'bippa2d': r'\ours{}-2D', 'badmm2d': 'BADMM-2D', 'hot': 'HOT', 'halo': 'HALO', 'hello': 'HELLO'}


def load_grid(path):
    return RecordIndex(path, {(r['method'], r['platform'], r['family'], r['n'], r['tier']): r
                              for r in json.load(open(path))['results']})


def gget(gi, m, plat, f, n, tier):
    return gi[(m, plat, f, n, tier)]


def cell(r):
    """(text, accurate time or None)."""
    if r is None:
        return r'\textendash', None
    if r['status'] == 'accurate':
        return tm(r['time']), r['time']
    return fail_label([r]), None


def long_ot(st, oi, gi, plat):
    """Appendix: class A long table, every method with Time, eta_max and Mem for both tiers."""
    from lcot_data import long_table
    groups = []
    for p, f in OT_PROBLEMS:
        for L in LS:
            n = size(f, L)
            rows = [(r'\ours{}', {t: oi.get((plat, f, n, t)) for t in TIERS}),
                    (r'\ours{}-2D', {t: gget(gi, 'bippa2d', plat, f, n, t) for t in TIERS})]
            rows += [(NAMES[m], {t: get(st, m, f, n, t, plat) for t in TIERS}) for m in WIDE[plat]]
            groups.append((p, n, rows))
    return long_table(rf'{plat.upper()} results of all methods, class A.', f'tab:ot-all-{plat}', plat, groups, True)


def grid_table(gi):
    """Results with the grid structure on class A: one block per platform, Time and eta_max of each method."""
    out = [r'\begin{table}[H]', r'\centering',
           r'\caption{Methods using the grid structure on class A.}\label{tab:ot-grid}', r'\begin{scriptsize}',
           r'\setlength{\tabcolsep}{3.5pt}']
    for plat in ('cpu', 'gpu'):
        ms = GRID[plat]
        ncol = 2 + 2 * len(ms)
        out += [r'\begin{tabular}{lr' + 'rr' * len(ms) + '}', r'\toprule',
                rf'\multicolumn{{{ncol}}}{{l}}{{{plat.upper()}}} \\',
                '& & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{GRID_NAMES[m]}}}' for m in ms) + r' \\',
                ''.join(rf'\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}' for k in range(len(ms))),
                'Problem & $n$' + ' & Time & $\\eta_{\\max}$' * len(ms) + r' \\', r'\midrule']
        for tier in TIERS:
            out.append(tier_row(ncol, tier))
            for p, f in OT_PROBLEMS:
                for k, L in enumerate(LS):
                    n = size(f, L)
                    row = [p if k == 0 else '', str(L * L)]
                    for m in ms:
                        r = gget(gi, m, plat, f, n, tier)
                        x, _ = cell(r)
                        row += [x, sci(r['eta_max']) if r['status'] == 'accurate' else fail_eta(r)]
                    out.append(' & '.join(row) + r' \\')
            out.append(r'\midrule' if tier == 'M' else r'\bottomrule')
        out.append(r'\end{tabular}')
        if plat == 'cpu':
            out.append(r'\par\medskip')
    return out + [r'\end{scriptsize}', r'\end{table}', '']


def badmm_table(st, oi, gi):
    """Times of BIPP vs BADMM (general cost) and BIPP-2D vs BADMM-2D (grid structure) on class A, one table."""
    cols = [(r'\ours{}', lambda pl, f, n, t: oi.get((pl, f, n, t))),
            ('BADMM', lambda pl, f, n, t: get(st, 'badmm_ot_' + pl, f, n, t, pl)),
            (r'\ours{}-2D', lambda pl, f, n, t: gget(gi, 'bippa2d', pl, f, n, t)),
            ('BADMM-2D', lambda pl, f, n, t: gget(gi, 'badmm2d', pl, f, n, t))]
    ncol = 2 + 2 * len(cols)
    out = [r'\begin{table}[!htbp]', r'\centering',
           r'\caption{Times (s) of \ours{} and BADMM on class A.}\label{tab:ot-badmm}', r'\begin{footnotesize}',
           r'\setlength{\tabcolsep}{3.6pt}', r'\begin{tabular}{lr' + 'r' * (2 * len(cols)) + '}', r'\toprule',
           r'& & \multicolumn{4}{c}{CPU} & \multicolumn{4}{c}{GPU} \\',
           r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}',
           r'& & \multicolumn{2}{c}{General cost} & \multicolumn{2}{c}{Grid} & \multicolumn{2}{c}{General cost} & \multicolumn{2}{c}{Grid} \\',
           r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
           'Problem & $n$ & ' + ' & '.join(c for _ in range(2) for c, _g in cols) + r' \\', r'\midrule']
    for tier in TIERS:
        out.append(tier_row(ncol, tier))
        for p, f in OT_PROBLEMS:
            for k, L in enumerate(LS):
                n = size(f, L)
                row = [p if k == 0 else '', str(n)]
                for plat in ('cpu', 'gpu'):
                    for _, getter in cols:
                        row.append(cell(getter(plat, f, n, tier))[0])
                out.append(' & '.join(row) + r' \\')
        out.append(r'\midrule' if tier == 'M' else r'\bottomrule')
    return out + [r'\end{tabular}', r'\end{footnotesize}', r'\end{table}', '']


def screen(st):
    """Screening on the two class A problems at L = 64."""
    keys = [(p, f, t) for p, f in OT_PROBLEMS if f in ('OT_WN', 'OT_CI') for t in TIERS]
    fams = [(p, f) for p, f in OT_PROBLEMS if f in ('OT_WN', 'OT_CI')]
    ncol = 1 + len(keys)
    out = [r'\begin{table}[H]', r'\centering',
           r'\caption{Screening times (s), class A, $m=n=4096$.}\label{tab:ot-screen}',
           r'\begin{scriptsize}', r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{l' + 'r' * len(keys) + '}',
           r'\toprule', ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{p}}}' for p, _ in fams) + r' \\',
           ''.join(rf'\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}' for k in range(len(fams))),
           'Method & ' + ' & '.join(t for _, _, t in keys) + r' \\', r'\midrule']
    for plat in ('cpu', 'gpu'):
        ms = sorted({m for (m, f, n, t, pl), c in st.items() if pl == plat and c['stage'] == 'screening'},
                    key=lambda m: NAMES.get(m, m).lower())
        grid = {m: [cell(get(st, m, f, 4096, t, plat)) if (m, f, 4096, t, plat) in st
                    else (r'\textendash', None) for _, f, t in keys] for m in ms}
        best = []
        for k in range(len(keys)):
            acc = [grid[m][k][1] for m in ms if grid[m][k][1] is not None]
            best.append(tm(min(acc)) if acc else None)
        if plat == 'gpu':
            out.append(r'\midrule')
        out.append(rf'\multicolumn{{{ncol}}}{{l}}{{{plat.upper()}}} \\')
        for m in ms:
            row = [rf'\textbf{{{x}}}' if t is not None and tm(t) == best[k] else x for k, (x, t) in enumerate(grid[m])]
            out.append(NAMES.get(m, m) + ' & ' + ' & '.join(row) + r' \\')
    return out + [r'\bottomrule', r'\end{tabular}', r'\end{scriptsize}', r'\end{table}', '']


def main():
    status, ours_path, outdir, grid_path = sys.argv[1:5]
    st = load(status)
    oi = load_ours(ours_path)
    gi = load_grid(grid_path)
    os.makedirs(outdir, exist_ok=True)
    stamp = [f'% generated by make_lcot_ot_tables.py from {os.path.basename(status)} and '
             f'{os.path.basename(ours_path)}', OTNUM]
    open(os.path.join(outdir, 'tab_ot_badmm.tex'), 'w').write('\n'.join(stamp + badmm_table(st, oi, gi)) + '\n')
    open(os.path.join(outdir, 'tab_ot_all.tex'), 'w').write(
        '\n'.join(stamp + long_ot(st, oi, gi, 'cpu') + [r'\bigskip'] + long_ot(st, oi, gi, 'gpu')) + '\n')

    open(os.path.join(outdir, 'tab_ot_grid.tex'), 'w').write('\n'.join(stamp + grid_table(gi) + screen(st)) + '\n')
    print('written to', outdir)


if __name__ == '__main__':
    main()
