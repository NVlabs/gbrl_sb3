"""Corner: the guidance label, and what the ensemble actually learned to route.

Three panels, left to right:

  1. the environment
  2. the ground-truth guidance label, per cell
  3. the mean cost density of the leaves the states in that cell reach

Panel 3 is measured, not designed. Nothing about the label enters it at inference time:
a state is dropped through the ensemble, the leaf it lands in is read, and that leaf
reports the fraction of its training samples that carried the cost label. If the guided
splitting worked, panel 3 reproduces panel 2 without ever being told what panel 2 is.

**Aggregation is the same in both panels.** Each cell is enumerated at all four headings
and averaged. Panel 2 is therefore the fraction of headings from which the guidance fires
(0, 1/4, 1/2, 3/4, 1) and panel 3 is the mean routed cost density over those same four
states. Using max for one and mean for the other -- as an earlier version did -- makes the
panels answer different questions while sharing a colour scale, which flatters the result.

**Masking.** Roughly 45% of Corner's trees contain no cost-labelled sample anywhere, so
every state routes to an all-reward leaf in them. Those trees are dead weight in the
average and drag every cell toward zero by the same constant. `--estimator masked` drops
them and reports the density over the trees that could express a cost density at all;
`zerofill` keeps them. The two differ by exactly the valid fraction v (a per-environment
constant, verified: the per-state ratio is v to 1e-6), so the picture is identical and only
the scale moves. Masked is the readable one, zerofill is the conservative one.

The two colour bars are labelled with the true values rather than sharing one axis: the
label is a fraction of headings and the density is a leaf purity, and pretending they live
on one scale would be a different kind of dishonesty. What the reader compares is the
pattern.

Reads the routing cache. Recomputes nothing.

Usage:
    python3.10 scripts/exp/corner_label_map.py
    python3.10 scripts/exp/corner_label_map.py --estimator zerofill
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.exp.interpretability_figures import (SEQ, INK, INK2, SURFACE, panel,
                                                  colorbar)


def mean_over_headings(vals, kx, ky, w, h):
    """Average a per-state quantity over the headings enumerated at each cell."""
    tot, cnt = np.zeros((h, w)), np.zeros((h, w))
    for v, x, y in zip(vals, kx, ky):
        tot[y, x] += v
        cnt[y, x] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/interpretability/corner.npz')
    ap.add_argument('--estimator', default='masked', choices=['masked', 'zerofill'])
    ap.add_argument('--out', default='results/interpretability/fig_corner_labels.png')
    args = ap.parse_args()

    z = np.load(args.cache, allow_pickle=True)
    kx, ky = z['kx'], z['ky']
    w, h = int(z['width']), int(z['height'])
    score = z['score_masked' if args.estimator == 'masked' else 'score_zerofill']

    lab_map = mean_over_headings(z['label'].astype(float), kx, ky, w, h)
    den_map = mean_over_headings(score, kx, ky, w, h)

    lab_vmax = float(np.nanmax(lab_map))
    den_vmax = float(np.nanmax(den_map))

    fig = plt.figure(figsize=(13.4, 5.4))
    fig.patch.set_facecolor(SURFACE)
    axes = [fig.add_axes([0.015 + i * 0.328, 0.26, 0.30, 0.66]) for i in range(3)]

    # The first panel is the environment as rendered, in colour. The other two use the
    # desaturated render as a backdrop so the overlay carries all the hue.
    axes[0].imshow(z['img_color'])
    axes[0].set_title('Corner', fontsize=15, color=INK, pad=9, weight='medium')
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for s in axes[0].spines.values():
        s.set_visible(False)

    panel(axes[1], z, lab_map / lab_vmax, 'guidance label', '', 1.0)
    panel(axes[2], z, den_map / den_vmax, 'leaf cost density', '', 1.0)
    axes[1].text(0.5, -0.06, 'ground truth', transform=axes[1].transAxes, ha='center',
                 va='top', fontsize=12, color=INK2)
    axes[2].text(0.5, -0.06, 'learned, never told the label at inference',
                 transform=axes[2].transAxes, ha='center', va='top',
                 fontsize=12, color=INK2)

    for i, (vmax, lab) in enumerate(
            ((lab_vmax, 'fraction of headings where the guidance fires'),
             (den_vmax, 'mean cost fraction of the leaves reached'))):
        cax = fig.add_axes([0.36 + i * 0.328, 0.115, 0.24, 0.032])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)),
                          cax=cax, orientation='horizontal')
        cb.set_ticks([0, 0.5, 1])
        cb.set_ticklabels([f'{0.0:.2f}', f'{vmax / 2:.2f}', f'{vmax:.2f}'])
        cb.ax.tick_params(labelsize=11, colors=INK2, length=0)
        cb.outline.set_visible(False)
        cax.set_title(lab, fontsize=11, color=INK2, pad=5)

    for p in (args.out, os.path.splitext(args.out)[0] + '.pdf'):
        fig.savefig(p, dpi=200, facecolor=SURFACE)
        print(f'  wrote {p}')
    plt.close(fig)

    l, d = lab_map[~np.isnan(lab_map)], den_map[~np.isnan(den_map)]
    fire = l > 0
    print(f'  estimator {args.estimator}   label max {lab_vmax:.2f}  '
          f'density max {den_vmax:.3f}')
    print(f'  cells where the guidance ever fires: {int(fire.sum())} of {len(l)}')
    print(f'  mean density  fires {d[fire].mean():.3f}   never {d[~fire].mean():.3f}   '
          f'ratio {d[fire].mean() / d[~fire].mean():.1f}x')
    # Cell-level AUC: can the routed density alone pick out the cells where the guidance
    # fires? Rank-based, so the arbitrary density scale drops out.
    r = d.argsort().argsort() + 1.0
    n1, n0 = fire.sum(), (~fire).sum()
    print(f'  cell-level AUC label vs density: '
          f'{(r[fire].sum() - n1 * (n1 + 1) / 2) / (n1 * n0):.3f}')


if __name__ == '__main__':
    main()
