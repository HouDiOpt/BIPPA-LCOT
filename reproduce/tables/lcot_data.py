"""Shared benchmark data for the LCOT paper tables and figures.

Tier M uses crossover-off cells for interior-point methods. Tier H uses
crossover-on cells. BIPPA results are read from their own records.
"""
import json
import os
from pathlib import Path
import sys

# Paper labels and catalog family identifiers.
PROBLEMS = [('B1', 'S1'), ('B2', 'S2'), ('C1', 'S3'), ('C2', 'A1'), ('C3', 'S4'), ('C4', 'A3'),
            ('D1', 'S7'), ('D2', 'S6'), ('D3', 'S5')]
# class A (plain OT, DOTmark), tables of make_lcot_ot_tables.py
OT_PROBLEMS = [('A1', 'OT_WN'), ('A2', 'OT_CI')]
FAMILY = dict(PROBLEMS + OT_PROBLEMS)
PAPER = {f: p for p, f in PROBLEMS + OT_PROBLEMS}
CAPACITY_FAMILIES = ('S1', 'S2')
TIERS = ['M', 'H']
SIZES = {'cpu': [4096], 'gpu': [4096, 16384]}
TOL = {'M': '10^{-5}', 'H': '10^{-8}'}
GOOD = ('accurate', 'inaccurate')
GIB = 2.0 ** 30

NAMES = {'gurobi_bar': 'Gurobi-Bar', 'gurobi_ds': 'Gurobi-DS', 'cplex_bar': 'CPLEX-Bar', 'cplex_ds': 'CPLEX-DS',
         'mosek_ipm': 'MOSEK-IPM', 'lemon_net': 'LEMON-Net', 'cplex_net': 'CPLEX-Net', 'lemon_cs': 'LEMON-CS',
         'ieppa': 'iEPPA', 'hprc': 'HPR-LP', 'cupdlpx': 'cuPDLPx', 'cuopt_pdlp': 'cuOpt-PDLP',
         'gurobi_pdhg': 'Gurobi-PDHG'}
# method classes of the main tables (kept methods only; the class-A methods only for A1 and A2)
CLASSES = {'cpu': [('Simplex', ['gurobi_ds', 'cplex_ds']),
                   ('Interior point', ['gurobi_bar', 'cplex_bar', 'mosek_ipm']),
                   ('Network flow and iEPPA', ['lemon_net', 'cplex_net', 'lemon_cs', 'ieppa']),
                   ('First-order', ['gurobi_pdhg'])],
           'gpu': [('First-order', ['hprc', 'cupdlpx', 'cuopt_pdlp'])]}
NOX = ('gurobi_bar', 'cplex_bar', 'mosek_ipm', 'gurobi_pdhg')
# Simplex methods : their tolerances are pivot tolerances, not stopping tolerances, so they are
# run with 1e-8 in both tiers; tier M shows the tier-H cell.
SIMPLEX = ('gurobi_ds', 'cplex_ds', 'cplex_net', 'lemon_net', 'pot_emd')


def record_read(source, record_id):
    """Append a renderer, record filename and entry ID to the optional audit log."""
    destination = os.environ.get('BIPPA_RENDER_RECORD_LOG')
    if destination:
        with open(destination, 'a', encoding='utf-8') as stream:
            stream.write(f'{Path(sys.argv[0]).name}\t{Path(source).name}\t{record_id}\n')


class RecordIndex(dict):
    """Log lookups after the renderer has selected the applicable records."""

    def __init__(self, source, records, section=''):
        super().__init__(records)
        self.source = source
        self.section = section

    def __getitem__(self, key):
        record = super().__getitem__(key)
        record_id = record.get('id', key)
        record_read(self.source, f'{self.section}/{record_id}' if self.section else record_id)
        return record

    def get(self, key, default=None):
        return self[key] if key in self else default


def simplex_h(out):
    """Replace the tier-M cell of every simplex method by its tier-H cell, in a dict keyed (m, f, n, tier, plat)."""
    for (m, f, n, t, p), c in list(out.items()):
        if t == 'H' and m in SIMPLEX:
            out[(m, f, n, 'M', p)] = dict(c, tier='M')
    return out


LABEL = {'TL': r'\underline{3600.0}', 'ML': 'ML', 'failed_accuracy': 'F', 'failed_no_solution': 'E', 'not_run': 'n.r.'}


def methods(plat, fam):
    ms = [m for _, mem in CLASSES[plat] for m in mem]
    return ms if fam in CAPACITY_FAMILIES else [m for m in ms if m not in ('lemon_net', 'cplex_net', 'lemon_cs', 'ieppa')]


def load_status(path):
    """(method, family, n, tier, platform) -> cell; main results take precedence over screening,
    and tier M of the interior-point methods uses the crossover-off cell."""
    d = json.load(open(path))
    out = {}
    for c in d['results'].values():
        key = (c['method'], c['family'], c['n'], c['tier'], c['platform'])
        if key not in out or c['stage'] == 'main':
            out[key] = c
    for (m, f, n, t, p), c in list(out.items()):
        if t == 'M' and m.endswith('_nox') and m[:-4] in NOX:
            out[(m[:-4], f, n, t, p)] = dict(c, method=m[:-4])     # also where no crossover-on cell exists
    return RecordIndex(path, simplex_h(out))


def load_ours(path):
    """Index BIPPA records by platform, family, size and tier."""
    d = json.load(open(path))
    rows = d.get('results', d) if isinstance(d, dict) else d
    rows = rows.values() if isinstance(rows, dict) else rows
    out = {}
    for r in rows:
        fam = r.get('family') if r.get('family') in PAPER else FAMILY.get(r.get('problem'))
        if fam is None:
            continue
        out[(r['platform'], fam, r['n'], r['tier'])] = r
    return RecordIndex(path, out)


def ours(idx, plat, fam, n, tier):
    return idx[(plat, fam, n, tier)]


def cells(st, plat, fam, n, tier, members):
    return [dict(st[(m, fam, n, tier, plat)], method=m) for m in members if (m, fam, n, tier, plat) in st]


def pick(recs):
    """Fastest accurate member, else None."""
    ok = [r for r in recs if r['status'] == 'accurate']
    return min(ok, key=lambda r: r['time']) if ok else None


# Underline the time of an inaccurate result or a run at the time limit.
# A class without an accurate member shows the smallest available residual,
# or the first applicable status in FAIL_ORDER.
RETURNED = ('inaccurate', 'failed_accuracy', 'TL')
FAIL_ORDER = ('failed_no_solution', 'ML', 'not_run')


def under(r):
    """Underlined time of an inaccurate result."""
    return LABEL['TL'] if r['status'] == 'TL' else r'\underline{' + tm(r['time']) + '}'


def fail_member(recs):
    if not recs:
        return None
    ret = [r for r in recs if r['status'] in RETURNED]
    if ret:
        with_eta = [r for r in ret if r.get('eta_max') is not None]
        return min(with_eta, key=lambda r: r['eta_max']) if with_eta else ret[0]
    st = {r['status'] for r in recs}
    top = next((s for s in FAIL_ORDER if s in st), sorted(st)[0])
    return next(r for r in recs if r['status'] == top)


def fail_label(recs):
    if not recs:
        return None
    r = fail_member(recs)
    return under(r) if r['status'] in RETURNED else LABEL.get(r['status'], r['status'])


def fail_eta(r):
    """eta_max of an inaccurate returned point or at the time limit, if available."""
    return sci(r['eta_max']) if r is not None and r.get('status') in RETURNED and r.get('eta_max') is not None \
        else r'\textendash'


def fail_mem(r, plat):
    """Peak memory of an inaccurate result."""
    return mem(r, plat) if r is not None and r.get('status') in RETURNED else r'\textendash'


def best_accurate(st, plat, fam, n, tier):
    """Fastest accurate compared method on the same platform."""
    recs = [r for r in cells(st, plat, fam, n, tier, methods(plat, fam)) if r['status'] == 'accurate']
    return min(recs, key=lambda r: r['time']) if recs else None


def sci(x):
    m, e = f'{x:.1e}'.split('e')
    return rf'\otnum{{{m}}}{{{"-" if e[0] == "-" else "+"}}}{{{e[1:]}}}'


def tm(t):
    return f'{t:.1f}'


def mem(rec, plat):
    b = rec.get('peak_gpu_bytes') if plat == 'gpu' else rec.get('peak_rss_bytes')
    return f'{b / GIB:.1f}' if b else r'\textendash'


# ---- appendix long tables: every method with Time, eta_max and memory for both tiers ----
def rec_cells(r, plat):
    """(time, eta_max, memory, accurate time or None) of one record; r None = method not applicable."""
    dash = r'\textendash'
    if r is None:
        return dash, dash, dash, None
    s = r.get('status')
    if s == 'accurate':
        return tm(r['time']), sci(r['eta_max']), mem(r, plat), r['time']
    if s in RETURNED:
        return under(r), fail_eta(r), fail_mem(r, plat), None
    return LABEL.get(s, s), dash, dash, None


def long_table(caption, label, plat, groups, show_n, sep=None):
    """groups: [(problem, n, [(method name, {tier: record})])]. Full-width longtable, bold = fastest accurate."""
    ncol = 9 if show_n else 8
    sep = sep or ('10pt' if show_n else '12.5pt')   # fill the text width
    lead = 'l' + ('r' if show_n else '') + 'l'
    first = 3 if show_n else 2
    tiers = ' & '.join(rf'\multicolumn{{3}}{{c}}{{Tier {t} (${{\rm tol}}={TOL[t]}$)}}' for t in TIERS)
    rules = ''.join(rf'\cmidrule(lr){{{first + 1 + 3 * k}-{first + 3 + 3 * k}}}' for k in range(len(TIERS)))
    cols = 'Problem' + (' & $n$' if show_n else '') + r' & Method' + \
        r' & Time & $\eta_{\max}$ & Mem' * len(TIERS) + r' \\'
    head = [r'\toprule', ' & ' * (first - 1) + ' & ' + tiers + r' \\', rules, cols, r'\midrule']
    out = [r'\begingroup\footnotesize\setlength{\tabcolsep}{' + sep + r'}\setlength{\LTleft}{\fill}\setlength{\LTright}{\fill}',
           r'\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}\setlength{\LTcapwidth}{\textwidth}',
           r'\begin{longtable}{@{}' + lead + 'rrr' * len(TIERS) + '@{}}',
           rf'\caption{{{caption}}}\label{{{label}}}\\'] + head + [r'\endfirsthead'] + \
          [rf'\multicolumn{{{ncol}}}{{l}}{{\itshape Table~\ref{{{label}}} (continued)}}\\'] + head + \
          [r'\endhead', r'\bottomrule', r'\endlastfoot']
    for g, (p, n, rows) in enumerate(groups):
        cells_ = [[rec_cells(recs.get(t), plat) for t in TIERS] for _, recs in rows]
        best = []
        for k in range(len(TIERS)):
            acc = [c[k][3] for c in cells_ if c[k][3] is not None]
            best.append(tm(min(acc)) if acc else None)
        for i, ((name, _), c) in enumerate(zip(rows, cells_)):
            fields = []
            for k in range(len(TIERS)):
                t, e, mm, acc = c[k]
                if acc is not None and tm(acc) == best[k]:
                    t = rf'\textbf{{{t}}}'
                fields += [t, e, mm]
            newp = i == 0 and (g == 0 or groups[g - 1][0] != p)
            lab = [p if newp else ''] + ([str(n) if i == 0 else ''] if show_n else [])
            out.append(' & '.join(lab + [name] + fields) + r' \\' + ('*' if i == 0 else ''))
        if g < len(groups) - 1:
            out.append(r'\addlinespace[3pt]')
    return out + [r'\end{longtable}', r'\endgroup', '']
