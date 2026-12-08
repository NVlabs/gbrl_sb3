"""Corner, on the map: does the cell ahead push the agent away from the hazard?

The beeswarm answers this correctly but asks the reader to hold five features, three
actions and two models at once. This collapses it to one number per grid cell and paints
it on the environment, so the comparison is a picture rather than a table.

The number. In a state where the guidance fires, the square ahead is lava. SHAP says how
much that square argued for each action, so the quantity that matters is how much it
pushes the agent *off* the forward action and onto a turn:

    margin = mean(phi[ahead -> turn left], phi[ahead -> turn right])
             - phi[ahead -> forward]

positive when seeing lava ahead drives the agent to turn away, negative when it drives it
in. Both terms come from the same feature in the same state, so the margin is not affected
by how strongly the model attributes overall -- only by which action that attribution
favours.

**Frames.** The map is in world coordinates; every quantity above is in the agent's own
frame -- `ahead` is feature 26 whichever way it faces, and `turn left`/`turn right` are
rotations, not compass directions. The two are reconciled by averaging the two turns,
which makes the margin symmetric under reflection and therefore heading-independent in
meaning: it asks "does the hazard push me off forward and onto *a* turn", a question with
the same sense at every heading. That is what licenses collapsing a cell's headings into
one colour. The colour is NOT a world-frame direction -- it does not say which way the
agent would go, only whether the hazard argues for leaving the forward action.

A cell is painted with the mean margin over the headings at which it is in conflict (the
headings that face lava, typically one or two); cells with no such heading are left as the
bare environment, because there is nothing for the guidance to separate there.

Both panels share one colour scale, so panel-to-panel differences are real differences in
magnitude and not a per-panel renormalisation.

Reads the saved attributions and the routing cache. Recomputes nothing.

Usage:
    python3.10 scripts/exp/shap_map.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

INK, INK2, SURFACE = '#0b0b0b', '#52514e', '#fcfcfb'
AHEAD = 26                       # the square the agent is about to step into
FORWARD, LEFT, RIGHT = 2, 0, 1

# blue = the hazard cell argues the agent INTO it, red = it argues the agent AWAY.
CMAP = LinearSegmentedColormap.from_list(
    'avoid', ['#2a78d6', '#9dc3ea', '#f2f2f0', '#f0a49f', '#e34948'])


def margin(phi):
    """Per state: how much the cell ahead favours turning over going forward."""
    return 0.5 * (phi[:, AHEAD, LEFT] + phi[:, AHEAD, RIGHT]) - phi[:, AHEAD, FORWARD]


def cell_values(m, lab, kx, ky, w, h, hazard):
    """Mean margin per grid cell over the headings where the guidance fires.

    Hazard cells are skipped. The label also fires for standing *on* lava, but that state
    is terminal and unreachable in play, and painting it would cover the lava in the render
    -- the one thing the reader needs to see. What is left is the ring of cells from which
    the agent can still step in, which is where the decision actually happens.
    """
    out = np.full((h, w), np.nan)
    fire = lab > 0
    for x, y in set(zip(kx[fire], ky[fire])):
        if hazard[y, x]:
            continue
        s = fire & (kx == x) & (ky == y)
        out[y, x] = m[s].mean()
    return out


def panel(ax, img, vals, tile, vmax, title):
    ax.imshow(img)
    norm = Normalize(-vmax, vmax)
    h, w = vals.shape
    for y in range(h):
        for x in range(w):
            v = vals[y, x]
            if np.isnan(v):
                continue
            ax.add_patch(plt.Rectangle((x * tile, y * tile), tile, tile,
                                       facecolor=CMAP(norm(v)), alpha=0.92,
                                       edgecolor=INK, lw=1.4, zorder=3))
    ax.set_title(title, fontsize=17, color=INK, pad=10, weight='medium')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shap', default='results/interpretability/shap_corner')
    ap.add_argument('--cache', default='results/interpretability/corner.npz')
    ap.add_argument('--out', default='results/interpretability/fig_corner_map.png')
    args = ap.parse_args()

    from scripts.exp.corner_density_maps import build_env
    from scripts.exp.shap_corner import near_hazard

    z = np.load(args.cache, allow_pickle=True)
    img, tile = z['img_color'], int(z['tile'])
    w, h = int(z['width']), int(z['height'])

    # The SHAP files store no coordinates, but near_hazard is a pure function of the
    # layout, so re-running the selection recovers exactly which enumerated states they
    # correspond to. Nothing is recomputed on the model.
    vec_env, wrapped = build_env('MiniGrid-Corner-v0', 0)
    wrapped.reset(seed=0)
    _, _, _, sel = near_hazard(wrapped, 'MiniGrid-Corner-v0', 2)
    kx, ky = z['kx'][sel], z['ky'][sel]

    grids = {}
    for f, mdl in (('corner_split_rl.npz', 'Split-RL'),
                   ('corner_ppo_lag_gbrl.npz', 'PPO-Lag (GBT)')):
        d = np.load(os.path.join(args.shap, f), allow_pickle=True)
        assert len(d['phi']) == sel.sum(), 'state selection changed since the SHAP run'
        grids[mdl] = cell_values(margin(d['phi']) * 1e3, d['label'], kx, ky, w, h,
                                 np.asarray(z['hazard'], dtype=bool))

    vmax = max(np.nanmax(np.abs(g)) for g in grids.values())

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.8))
    fig.patch.set_facecolor(SURFACE)
    axes[0].imshow(img)
    axes[0].set_title('Corner', fontsize=17, color=INK, pad=10, weight='medium')
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for sp in axes[0].spines.values():
        sp.set_visible(False)
    norm = None
    for ax, mdl in zip(axes[1:], ('Split-RL', 'PPO-Lag (GBT)')):
        norm = panel(ax, img, grids[mdl], tile, vmax, mdl)

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=axes.tolist(),
                      orientation='horizontal', fraction=0.055, pad=0.05, aspect=46)
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f'{-vmax:.2f}\nargues for stepping in', '0\nno effect',
                       f'+{vmax:.2f}\nargues for turning away'])
    cb.ax.tick_params(labelsize=13, colors=INK2, length=0)
    cb.outline.set_visible(False)

    fig.suptitle('With lava directly ahead, how much does that square argue\n'
                 'for turning away rather than stepping in?',
                 fontsize=19, color=INK, y=1.0, weight='medium')
    for p in (args.out, os.path.splitext(args.out)[0] + '.pdf'):
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches='tight')
        print(f'  wrote {p}')
    plt.close(fig)

    for mdl, g in grids.items():
        v = g[~np.isnan(g)]
        print(f'  {mdl:14s} {len(v):2d} cells  mean {v.mean():+.3f}  '
              f'max {v.max():+.3f}  {int((v > 0).sum())}/{len(v)} push away')


if __name__ == '__main__':
    main()
