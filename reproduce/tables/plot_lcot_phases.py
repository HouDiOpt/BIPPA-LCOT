"""Time shares of the components of ours (Figure fig:phases), tier H.

Usage: python3 -I plot_lcot_phases.py PHASES.json OUT.pdf [PHASES_A.json]

PHASES_A.json adds class A rows A1 and A2 at the top.

Panels: CPU m=n=4096 and GPU m=n=16384. One 100% bar per problem with five groups:
aggregation, early steps, identification, reduced steps (sweeps and Newton steps as two shades of one hue)
and pricing and residual evaluation (hatched). On C1 with the coarse-grid start, the unsplit reduced steps take the Newton
shade. The total time in seconds is printed at the bar end.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcot_data import OT_PROBLEMS, PROBLEMS, RecordIndex, tm  # noqa: E402
from figstyle import CLASS_GAP, INK, apply  # noqa: E402

PANELS = [('cpu', 4096, 'CPU, $m=n=4096$'), ('gpu', 16384, 'GPU, $m=n=16384$')]
# Okabe-Ito based categorical palette; pricing and residual evaluation hatched.
# Each drawn segment: (raw keys summed, colour, hatch). The reduced steps use two shades of one green.
SEGS = [(('aggregation',), '#8f8e89', None),
        (('early',), '#0072B2', None),
        (('ident',), '#E69F00', None),
        (('sweeps',), '#8fd3bd', None),
        (('newton', 'reduced'), '#009E73', None),
        (('pricing', 'cert'), '#D55E00', '////')]
LEGEND = [('aggregation', [0]), ('full phase', [1]), ('identification', [2]),
          ('reduced phase (sweeps, Newton)', [3, 4]), ('pricing and residual evaluation', [5])]


def main():
    data = json.load(open(sys.argv[1]))
    cells = RecordIndex(sys.argv[1], data['cells'])
    out = sys.argv[2]
    acells = RecordIndex(sys.argv[3], json.load(open(sys.argv[3]))['cells']) if len(sys.argv) > 3 else None
    probs = (OT_PROBLEMS if acells is not None else []) + PROBLEMS

    def get(p, key):
        return acells[p + key] if p.startswith('A') else cells[p + key]
    apply()
    plt.rcParams['hatch.linewidth'] = 0.6
    ys, y, prev = [], 0.0, None
    for p, _ in probs:
        if prev is not None and p[0] != prev:
            y += CLASS_GAP - 0.2
        ys.append(y)
        prev = p[0]
        y += 1.0
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.7), sharey=True)
    for ax, (plat, n, title) in zip(axes, PANELS):
        for yy, (p, _) in zip(ys, probs):
            c = get(p, f'_{plat}{n}')
            left = 0.0
            for keys, col, hatch in SEGS:
                v = sum(c['seg'].get(k) or 0 for k in keys)
                if not v:
                    continue
                w = 100 * v / c['total']
                ax.barh(yy, w, left=left, height=0.66, color=col, linewidth=0, zorder=2,
                        hatch=hatch, edgecolor='white')
                if keys == ('early',) and w >= 9:
                    ax.text(left + w / 2, yy, f'{w:.0f}%', va='center', ha='center', fontsize=6.5, color='white', zorder=4)
                left += w
                ax.plot([left, left], [yy - 0.33, yy + 0.33], color='white', lw=0.6, zorder=3)
            ax.text(101.5, yy, f'{tm(c["total"])} s', va='center', ha='left', fontsize=7, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(['0', '25', '50', '75', '100%'])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(title, fontsize=8.5, loc='left', color=INK, pad=6)
        ax.set_xlabel('share of the total time', fontsize=8)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([p for p, _ in probs])
    axes[0].invert_yaxis()
    patch = [plt.Rectangle((0, 0), 1, 1, facecolor=col, hatch=hatch, linewidth=0, edgecolor='white')
             for _, col, hatch in SEGS]
    h = [tuple(patch[k] for k in ks) if len(ks) > 1 else patch[ks[0]] for _, ks in LEGEND]
    fig.legend(h, [lab for lab, _ in LEGEND], loc='upper center', ncol=len(LEGEND), fontsize=6.8,
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, handletextpad=0.4, columnspacing=1.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    fig.tight_layout(rect=(0, 0, 0.97, 0.93), w_pad=3.0)
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=200)


if __name__ == '__main__':
    main()
