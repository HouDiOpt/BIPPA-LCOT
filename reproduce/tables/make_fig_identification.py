"""Figure 2: progression of the bound identification on one small grid instance.

Usage: python3 -I make_fig_identification.py DATA_DIR OUT.pdf

DATA_DIR holds switch.npz (P/U and classes after the initial phase), end.npz (P/U, classes and W at the
certified point) and summary.json. Classes: 0 = fixed at 0, 1 = fixed at U, 2 = free (R).
Panel (a) shows P/U with a sequential blue map on a logit scale clipped at 1e-3 (no entry is fixed yet), panel (b) the first partition and
panel (c) the final partition with two change markers: entries free at (b) that end fixed (medium orange tint of the
free colour) and entries fixed at (b) that pricing returned to the free set (purple dots).
Rendered with the pgf backend (pdflatex, Computer Modern) so that the fonts match the paper.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402
from lcot_data import record_read  # noqa: E402

plt.rcParams.update({'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False, 'font.family': 'serif', 'font.size': 8,
                     'pgf.preamble': r'\usepackage{amsmath}\newcommand{\cR}{\mathcal{R}}'})
INK = '#39434f'      # lines and text
UCOL = '#8e98a4'     # fixed at U
ACCENT = '#c0420e'   # free entries
PALE = '#f0a35a'     # free at the identification, fixed at the end (medium tint of ACCENT)
BACK = '#5a2d91'     # fixed at the identification, returned to the free set by pricing
SEQ = LinearSegmentedColormap.from_list('pu', ['#ffffff', '#9ecae1', '#3a78b8', '#123f73'])
CLS = ListedColormap(['#ffffff', UCOL, ACCENT, PALE])
CM = 1 / 2.54


EPS = 1e-3  # P/U in [EPS, 1 - EPS] spans the whole map (logit scale), so values between the bounds stand out


def _fwd(x):
    x = np.clip(np.asarray(x, dtype=float), EPS, 1 - EPS)
    return np.log(x / (1 - x))


def _inv(y):
    return 1 / (1 + np.exp(-np.asarray(y, dtype=float)))


def panel(ax, img, cmap, vmax, norm=None):
    kw = dict(norm=norm) if norm is not None else dict(vmin=0, vmax=vmax)
    im = ax.imshow(img, cmap=cmap, interpolation='none', **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
        s.set_color(INK)
    return im


def main():
    d, out = sys.argv[1], sys.argv[2]
    sw, fi = np.load(os.path.join(d, 'switch.npz')), np.load(os.path.join(d, 'end.npz'))
    sm = json.load(open(os.path.join(d, 'summary.json')))
    record_read('switch.npz', 'classes')
    record_read('switch.npz', 'PU')
    record_read('end.npz', 'classes')
    for key in ('share_switch', 'share_final', 'n', 'certified'):
        record_read('summary.json', key)
    c0, c1 = sw['classes'], fi['classes']
    shrunk = (c0 == 2) & (c1 != 2)          # in W at (b), fixed at the end
    back = (c0 != 2) & (c1 == 2)            # fixed at (b), returned to W by pricing
    final = c1.astype(float).copy()
    final[shrunk] = 3
    fig = plt.figure(figsize=(14.6 * CM, 4.5 * CM))
    w = 0.175
    h, y0 = w * 14.6 / 4.5, 0.22
    xs = [0.03, 0.29, 0.53]
    axes = [fig.add_axes([x, y0, w, h]) for x in xs]
    im = panel(axes[0], sw['PU'], SEQ, 1.0, norm=FuncNorm((_fwd, _inv), vmin=EPS, vmax=1 - EPS))
    panel(axes[1], c0, CLS, 3)
    panel(axes[2], final, CLS, 3)
    r, c = np.nonzero(back)
    axes[2].scatter(c, r, s=2.2, marker='o', facecolor=BACK, edgecolor='none', zorder=3)
    axes[2].set_xlim(-0.5, c0.shape[1] - 0.5)
    axes[2].set_ylim(c0.shape[0] - 0.5, -0.5)
    cax = fig.add_axes([xs[0] + w + 0.008, y0, 0.009, h])
    cb = fig.colorbar(im, cax=cax, ticks=[EPS, 1 - EPS])
    cb.ax.set_yticklabels([r'$0$', r'$1$'])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, width=0.4, pad=1)
    labels = [(r'(a) full phase', None),
              (r'(b) identification', rf'$|\cR|={100 * sm["share_switch"]["free"]:.1f}\%\,mn$'),
              (r'(c) termination', rf'$|\cR|={100 * sm["share_final"]["free"]:.1f}\%\,mn$')]
    for ax, (a, b) in zip(axes, labels):
        ax.text(0.5, -0.07, a, transform=ax.transAxes, ha='center', va='top')
        if b:
            ax.text(0.5, -0.24, b, transform=ax.transAxes, ha='center', va='top', color='#555555')
    arrow = dict(arrowstyle='-|>', mutation_scale=7, lw=0.7, color=INK)
    starts = [xs[0] + w + 0.042, xs[1] + w + 0.012]
    for k in range(2):
        fig.add_artist(FancyArrowPatch((starts[k], y0 + h / 2), (xs[k + 1] - 0.012, y0 + h / 2),
                                       transform=fig.transFigure, **arrow))
    top, xb, xc = y0 + h, xs[1] + w / 2, xs[2] + w / 2
    fig.add_artist(plt.Line2D([xc, xc, xb], [top + 0.02, top + 0.08, top + 0.08], transform=fig.transFigure,
                              lw=0.7, color=INK))
    fig.add_artist(FancyArrowPatch((xb, top + 0.08), (xb, top + 0.02), transform=fig.transFigure, **arrow))
    fig.text((xb + xc) / 2, top + 0.095, 'pricing', ha='center', va='bottom')
    handles = [Patch(facecolor='#ffffff', edgecolor=INK, lw=0.4, label=r'at $0$'),
               Patch(facecolor=UCOL, edgecolor=INK, lw=0.4, label=r'at $U$'),
               Patch(facecolor=ACCENT, edgecolor=INK, lw=0.4, label=r'free ($\cR$)'),
               Patch(facecolor=PALE, edgecolor=INK, lw=0.4, label='fixed later'),
               Line2D([], [], ls='none', marker='o', ms=3.2, mfc=BACK, mec='none', label='returned by pricing')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(xs[2] + w + 0.02, y0 + h / 2), frameon=False,
               handlelength=1.0, handleheight=1.0, borderaxespad=0, labelspacing=0.55)
    fig.savefig(out)
    print(f'n={sm["n"]}, free {sm["share_switch"]["free"]:.3f} -> {sm["share_final"]["free"]:.3f}, '
          f'W->fixed {int(shrunk.sum())}, fixed->W {int(back.sum())}, certified {sm["certified"]}')


if __name__ == '__main__':
    main()
