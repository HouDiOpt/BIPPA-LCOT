"""Performance profiles (Dolan and More) of BIPP and the compared method classes of the main tables.

Usage (same data as tab:cpu and tab:gpu):
  python3 -I plot_lcot_profile.py comparators_classes_BD.json bippa_classes_BD.json comparators_class_A.json bippa_class_A.json OUT.pdf

Instances: classes A-D, CPU at n=4096 and GPU at n in {4096, 16384}, one panel per platform and tier. A method class
solves an instance with the time of its fastest accurate member (inaccurate, TL, ML, E and F runs count as unsolved),
exactly as in the main tables. ratio = time / best time over BIPP and the classes; unsolved = infinity.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import make_lcot_ot_tables as mod  # noqa: E402
from figstyle import INK, MUTED, apply  # noqa: E402
from lcot_data import PROBLEMS, SIZES, TIERS, cells, load_ours, load_status, methods, ours  # noqa: E402
from make_lcot_tables import MAIN_CPU, OT_CLASSES  # noqa: E402

STYLE = {'BIPP': dict(color='#2a78d6', lw=1.6, ls='-'),
         'Simplex': dict(color='#eb6834', lw=1.0, ls='--'),
         'Interior point': dict(color='#3b8f5a', lw=1.0, ls='-.'),
         'First-order': dict(color='#7a5bb8', lw=1.0, ls=':')}
LABEL = {'BIPP': 'BIPPA'}  # method name in the paper


def acc_time(recs):
    t = [r['time'] for r in recs if r.get('status') == 'accurate']
    return min(t) if t else math.inf


def instances(st, oi, sto, oio, plat, tier):
    """[{solver: time}] for one platform and tier."""
    out = []
    sizes = [4096] if plat == 'cpu' else SIZES['gpu']
    for n in sizes:
        for _, f in mod.OT_PROBLEMS:
            o = oio.get((plat, f, n, tier))
            d = {'BIPP': o['time'] if o and o.get('status') == 'accurate' else math.inf}
            if plat == 'cpu':
                for c, ms in OT_CLASSES['cpu'].items():
                    d[c] = acc_time([mod.get(sto, m, f, n, tier, 'cpu') for m in ms])
            else:
                d['First-order'] = acc_time([mod.get(sto, m, f, n, tier, 'gpu') for m in OT_CLASSES['gpu']])
            out.append(d)
        for _, f in PROBLEMS:
            o = ours(oi, plat, f, n, tier)
            d = {'BIPP': o['time'] if o.get('status') == 'accurate' else math.inf}
            if plat == 'cpu':
                for c, ms in MAIN_CPU:
                    ms = [m for m in ms if m in methods('cpu', f)]
                    d[c] = acc_time(cells(st, 'cpu', f, n, tier, ms)) if ms else math.inf
            else:
                d['First-order'] = acc_time(cells(st, 'gpu', f, n, tier, ['hprc', 'cupdlpx', 'cuopt_pdlp']))
            out.append(d)
    return out


def profile(insts, solver, taus):
    ratios = []
    for d in insts:
        best = min(d.values())
        ratios.append(d[solver] / best if math.isfinite(best) and math.isfinite(d[solver]) else math.inf)
    return [sum(r <= t for r in ratios) / len(ratios) for t in taus]


def main():
    st_bd, ours_bd, st_ot, ours_ot, out = sys.argv[1:6]
    st = load_status(st_bd)
    oi = load_ours(ours_bd)
    sto, oio = mod.load(st_ot), mod.load_ours(ours_ot)
    apply()
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.85), sharey=True)
    taus = [2 ** (k / 20) for k in range(0, 20 * 10 + 1)]
    for ax, (plat, tier) in zip(axes, [(p, t) for p in ('cpu', 'gpu') for t in TIERS]):
        insts = instances(st, oi, sto, oio, plat, tier)
        for s in [s for s in STYLE if s in insts[0]]:
            ax.step([math.log2(t) for t in taus], profile(insts, s, taus), where='post', label=LABEL.get(s, s), **STYLE[s])
        ax.set_title(f'{plat.upper()}, tier {tier} ({len(insts)} problems)', fontsize=8, color=INK)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(r'$\log_2\gamma$', color=INK)
        ax.grid(axis='y', color='#e6e5e1', lw=0.5)
    axes[0].set_ylabel('fraction of problems', color=MUTED)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print('written', out)


if __name__ == '__main__':
    main()
