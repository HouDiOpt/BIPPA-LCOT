"""Shared style of the LCOT result figures (reference palette, print at \\textwidth)."""
import matplotlib.pyplot as plt

SERIES = ['#2a78d6', '#eb6834']   # slot 1 blue, slot 2 orange (validated categorical order)
INK = '#2b2b2a'
MUTED = '#6b6a66'
CLASS_GAP = 0.7


def apply():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                         'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True, 'font.size': 8,
                         'axes.linewidth': 0.6, 'axes.edgecolor': '#8a8984', 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'legend.frameon': False})


def class_positions():
    """x positions of B1..D3 with a gap between the classes, and the class separators."""
    from lcot_data import PROBLEMS
    xs, x, prev, seps = [], 0.0, None, []
    for p, _ in PROBLEMS:
        if prev is not None and p[0] != prev:
            seps.append(x + (CLASS_GAP - 1) / 2 + 0.5 - 0.5 + 0.0)
            x += CLASS_GAP
        xs.append(x)
        prev = p[0]
        x += 1.0
    seps = [(xs[i - 1] + xs[i]) / 2 for i in range(1, len(xs)) if PROBLEMS[i][0][0] != PROBLEMS[i - 1][0][0]]
    return xs, [None] + seps
