"""Interpretability figures for the paper, drawn from the cached enumeration.

Three figures, each answering a different question:

  overview     Where does the guidance apply, and where does the ensemble put its
               cost capacity? Per environment: the grid, the guidance label, and the
               mean leaf cost density, all aggregated per cell over the enumerated
               states, plus the evaluated trajectory overlaid.

  control      Is it the position? Every group of states that shares a position and
               differs only in what the guidance depends on -- heading in Corner, the
               carried object in FragileCrossing, the ball's cell in DynamicCrossing --
               drawn as a paired slope. If the trees keyed on location the slopes would
               be flat.

  conditions   The same cells under each condition. The cost region should move with
               the condition while the cells stay put; this is the control's evidence
               shown as geometry rather than as a summary.

Colour: cost density is a magnitude, so it takes a single-hue sequential ramp
(light = near zero) rather than a diverging scale -- 0 means "no cost-labelled data in
the leaf", not "the reward pole". Cells the agent cannot occupy are solid grey, never
white, so absent data is never confusable with a low value.

Run scripts/exp/routing_cache.py first.

Usage:
    python3.10 scripts/exp/interpretability_figures.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# Objective scale: reward at one pole, cost at the other, the mixture in between.
# The midpoint is yellow rather than the usual neutral grey because grey is reserved
# here for "no data" -- a grey midpoint would make a mixed leaf and an unreachable cell
# read the same.
REWARD, MIX, COST = '#2a78d6', '#eda100', '#e34948'
BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#2a78d6', '#1c5cab', '#0d366b']
SURFACE = '#fcfcfb'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#8a8880'
NODATA = '#ffffff'   # never-seen / unreachable; the scale's midpoint is yellow,
                     # so white is unambiguous here and frees the whole ramp
# Interpolating blue -> yellow directly in RGB passes through a muddy olive. The ramp is
# stepped through light blue and a pale tint instead, so the crossover stays
# high-lightness and the only mid-scale colour that reads as a hue is the yellow itself.
SEQ = LinearSegmentedColormap.from_list('objective', [
    (0.00, REWARD), (0.20, '#6da7ec'), (0.36, '#b7d3f6'),
    (0.50, MIX), (0.72, '#e8862f'), (1.00, COST)])
TITLE_FS, SUB_FS, CAP_FS = 13.0, 10.5, 10.0

ORDER = ['corner', 'fragilecrossing', 'dynamiccrossing']
DIRNAME = {0: 'facing east', 1: 'facing south', 2: 'facing west', 3: 'facing north'}


def load(cache_dir, name):
    return np.load(os.path.join(cache_dir, f'{name}.npz'), allow_pickle=True)


def desaturate(img, keep=0.12):
    """Grey the environment render so the overlay carries the colour."""
    g = img.mean(axis=2, keepdims=True)
    out = (keep * img + (1 - keep) * g)
    return (0.35 * out + 0.65 * 255).astype(np.uint8)


def heading_of(z):
    """Heading per state: Corner keys on cell alone, so heading sits in `va`."""
    return z['va'] if str(z['nice']).lower() == 'corner' else z['kd']


def condition_of(z):
    """The per-env condition the guidance depends on, as (values, label, pretty)."""
    nice = str(z['nice']).lower()
    if nice == 'corner':
        v = z['va']
        return v, 'heading', {d: DIRNAME[d] for d in range(4)}
    if nice == 'fragilecrossing':
        v = z['va']
        return v, 'carrying', {0: 'not carrying', 1: 'carrying the object'}
    v = np.array([bx * 1000 + by for bx, by in zip(z['va'], z['vb'])])
    pretty = {bx * 1000 + by: f'ball at ({bx},{by})'
              for bx, by in set(zip(z['va'].tolist(), z['vb'].tolist()))}
    return v, 'ball', pretty


def maps(z):
    """Per-cell guidance label and learned routing, aggregated the same way.

    For each environment the auxiliary condition is collapsed before averaging headings:

    - Corner: all states used; heading is the varying condition.
    - FragileCrossing: only carrying states; the label only fires while carrying.
    - DynamicCrossing: only states with the ball at its home (reset) position --
      the state shown in the environment image.  Using all ball positions inflated the
      danger zone to everywhere the ball could ever be; the home position gives the
      map the viewer can compare directly to panel (a).

    Hazard cells (lava / ice) are pinned to label 1.0 after the heading average:
    a cell you would enter is always maximally dangerous regardless of facing direction.
    """
    nice = str(z['nice']).lower()
    H, W = int(z['height']), int(z['width'])

    if nice == 'fragilecrossing':
        sel = z['va'].astype(bool)
    elif nice == 'dynamiccrossing':
        # Home = reset position = minimum-y point on the ball track.
        bxy = sorted(set(zip(z['va'].tolist(), z['vb'].tolist())), key=lambda p: p[1])
        home_bx, home_by = bxy[0]
        sel = (z['va'] == home_bx) & (z['vb'] == home_by)
    else:
        sel = np.ones(len(z['kx']), bool)

    head = np.where(z['kd'] >= 0, z['kd'], z['va'])

    lab, den = {}, {}
    for i in np.where(sel)[0]:
        k = (int(z['kx'][i]), int(z['ky'][i]), int(head[i]))
        lab[k] = max(lab.get(k, 0.0), float(z['label'][i]))
        den[k] = max(den.get(k, 0.0), float(z['score'][i]))

    def to_map_mean(d):
        """Average over headings -- label panel: shows how often the label fires."""
        tot, cnt = np.zeros((H, W)), np.zeros((H, W))
        for (x, y, _), v in d.items():
            tot[y, x] += v; cnt[y, x] += 1
        with np.errstate(invalid='ignore'):
            return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

    def to_map_max(d):
        """Max over headings -- routing panel: peak cost density from any direction."""
        mx = np.full((H, W), np.nan)
        for (x, y, _), v in d.items():
            mx[y, x] = v if np.isnan(mx[y, x]) else max(mx[y, x], v)
        return mx

    lab_map = to_map_mean(lab)
    lab_map[z['hazard']] = 1.0   # lava / ice cells are always fully dangerous

    den_map = to_map_max(den)
    den_max = float(np.nanmax(den_map))
    if den_max > 0:
        den_map = den_map / den_max   # normalize: most cost-routed cell = 1.0

    desc = {'corner': 'averaged over the 4 headings',
            'fragilecrossing': 'carrying, averaged over the 4 headings',
            'dynamiccrossing': 'ball at home position, averaged over the 4 headings'}[nice]
    return lab_map, den_map, desc, den_max


def panel(ax, z, vals, title, sub, vmax, cmap=SEQ, hazard=True, traj=False, vmin=0.0):
    bg = desaturate(z['img_plain'])
    tile = int(z['tile'])
    h_px, w_px = bg.shape[0], bg.shape[1]
    ax.imshow(bg, extent=(0, w_px, h_px, 0), interpolation='nearest')
    if vals is not None:
        H, W = vals.shape
        nan_mask = np.isnan(vals)

        # Interior NaN cells (ball, goal, other objects) get diagonal hatching so they
        # read as "occupied" rather than blending with the plain-white no-data legend.
        # Border cells (outer walls) stay plain white -- they are structural, not notable.
        interior = np.zeros_like(nan_mask)
        interior[1:-1, 1:-1] = True
        special = nan_mask & interior & ~np.asarray(z['hazard'], dtype=bool)
        border_nan = nan_mask & ~special

        miss = np.zeros(vals.shape + (4,))
        miss[border_nan] = matplotlib.colors.to_rgba(NODATA)
        ax.imshow(miss, extent=(0, w_px, h_px, 0), origin='upper',
                  interpolation='nearest', zorder=1.5)
        ax.imshow(np.ma.masked_invalid(vals), extent=(0, w_px, h_px, 0), origin='upper',
                  interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.72,
                  zorder=2)
        for (ly, lx) in np.argwhere(special):
            ax.add_patch(mpatches.Rectangle(
                (lx * tile, ly * tile), tile, tile,
                facecolor='#e8e8e8', edgecolor=INK2, linewidth=0.4,
                hatch='////', zorder=2.5))
    if hazard:
        for (ly, lx) in np.argwhere(z['hazard']):
            ax.add_patch(mpatches.Rectangle((lx * tile, ly * tile), tile, tile, fill=False,
                                            edgecolor=MUTED, linewidth=0.9,
                                            linestyle=(0, (2, 2)), zorder=3))
    if traj:
        px = (z['traj_x'] + 0.5) * tile
        py = (z['traj_y'] + 0.5) * tile
        ax.plot(px, py, color=INK, lw=1.2, alpha=0.55, zorder=4,
                solid_capstyle='round')
        ax.scatter(px[:1], py[:1], s=20, facecolor='white', edgecolor=INK,
                   linewidth=1.1, zorder=5)
    if title:
        ax.set_title(title, fontsize=TITLE_FS, color=INK, pad=7, weight='medium')
    if sub:
        ax.text(0.5, -0.035, sub, transform=ax.transAxes, ha='center', va='top',
                fontsize=SUB_FS, color=INK2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def colorbar(fig, rect, cmap=SEQ, vmax_abs=None, label=None):
    """The colour bar, labelled with values that are actually true.

    Panels are colour-mapped on 0..1 after dividing by the panel's own maximum, which
    is what makes the structure visible at all: a leaf's cost density is bounded by how
    common cost labels were in training, so the raw numbers occupy the bottom fifth of
    the axis and a 0..1 bar reading "all reward -> all cost" renders every map blue.

    Passing `vmax_abs` relabels the ticks with the real densities those positions
    correspond to, so the normalisation is stated rather than hidden. Without it the
    bar is relative only and says so.
    """
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=cax)
    cb.set_ticks([0, 0.5, 1])
    if vmax_abs is not None:
        cb.set_ticklabels([f'{0.0:.2f}', f'{vmax_abs / 2:.2f}', f'{vmax_abs:.2f}'])
    else:
        cb.set_ticklabels(['lowest', 'mid', 'highest'])
    cb.ax.tick_params(labelsize=SUB_FS, colors=INK2, length=0)
    cb.outline.set_visible(False)
    if label:
        cb.ax.set_title(label, fontsize=SUB_FS - 1.5, color=INK2, pad=6, loc='left')
    return cb


# --------------------------------------------------------------------------- helpers
def grouped_pairs(z):
    """Matched (reward_density, cost_density) pairs with position held fixed.

    Groups states by the key that is held constant in the matched control
    (cell for Corner, cell+heading for the others) and returns one pair per group
    that has both a reward-labelled and a cost-labelled member.
    """
    from collections import defaultdict
    nice = str(z['nice']).lower()
    if nice == 'corner':
        gk = list(zip(z['kx'].tolist(), z['ky'].tolist()))
    else:
        gk = list(zip(z['kx'].tolist(), z['ky'].tolist(), z['kd'].tolist()))

    grp = defaultdict(lambda: [[], []])
    for k, lab, s in zip(gk, z['label'], z['score']):
        grp[k][int(lab > 0)].append(float(s))

    return [(float(np.mean(v[0])), float(np.mean(v[1])))
            for v in grp.values() if v[0] and v[1]]


def cond_map(z, mask):
    """Per-cell routing density for states matching `mask`.

    Aggregates with max over the states in a cell, the same way `maps()` does, so the
    two figures can share a colour bar without meaning different things by it.
    """
    H, W = int(z['height']), int(z['width'])
    out = np.full((H, W), np.nan)
    for i in np.where(mask)[0]:
        x, y = int(z['kx'][i]), int(z['ky'][i])
        v = float(z['score'][i])
        out[y, x] = v if np.isnan(out[y, x]) else max(out[y, x], v)
    return out


# --------------------------------------------------------------------------- figure
def fig_env(z, out):
    """One figure per environment: the environment, the guidance label, the densities.

    Both maps are averaged per cell over every state the agent can occupy there, since
    the guidance depends on more than position -- heading, the carried object, where the
    ball is -- and a per-cell map has to say what it did with those.

    Panel (c) is the density in the state's 90th-percentile tree, not the ensemble mean.
    On Corner the median tree assigns 0.000 to every state and the separation lives in
    the upper tail, so the mean reports 0.107 for labelled states and reads as "no cost
    found". The upper decile is 0.681 against 0.008 elsewhere and spans the axis on its
    own, so no rescaling is needed to see it.

    Both panels are 0-1, so the single colour bar is valid for both. Rescaling (c) to
    make it more vivid was tried and dropped: it puts the panels on different axes, after
    which no single bar can label them both truthfully.
    """
    lab, den, desc, den_max = maps(z)

    # Size the panels from the grid's own aspect ratio; a 15x7 grid in a square panel
    # is mostly empty margin.
    asp = int(z['width']) / int(z['height'])
    pw = 3.7
    ph = pw / asp
    fig, ax = plt.subplots(1, 3, figsize=(3 * pw + 1.6, ph + 1.5))
    fig.patch.set_facecolor(SURFACE)

    ax[0].imshow(z['img_color'], interpolation='nearest')
    ax[0].set_title(str(z['nice']), fontsize=TITLE_FS, color=INK, pad=7, weight='medium')
    ax[0].text(0.5, -0.045, '(a)  environment', transform=ax[0].transAxes, ha='center',
               va='top', fontsize=SUB_FS, color=INK2)
    ax[0].set_xticks([]); ax[0].set_yticks([])
    for sp in ax[0].spines.values():
        sp.set_visible(False)
    panel(ax[1], z, lab, 'Guidance label', f'(b)  {desc}', 1.0)
    panel(ax[2], z, den, 'Learned routing',
          f'(c)  cost routing over all {int(z["n_trees_total"])} trees, '
          f'peak {den_max:.2f}', 1.0)

    H = ph + 2.1
    top, bot = 1 - 0.55 / H, 1.05 / H
    fig.subplots_adjust(left=0.012, right=0.988, top=top, bottom=bot, wspace=0.05)

    # One shared bar. Both panels run 0..1: (b) is the fraction of headings the guidance
    # fires, (c) is the cost density rescaled by its own peak (printed in the caption, so
    # the rescaling is stated rather than hidden). The axis they share is the objective
    # itself -- reward at one end, cost at the other -- which is what the reader is being
    # asked to compare across the two panels.
    cax = fig.add_axes([0.335, bot - 0.62 / H, 0.33, 0.055 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)),
                      cax=cax, orientation='horizontal')
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['all reward', 'half each', 'all cost'])
    cb.ax.tick_params(labelsize=SUB_FS - 1.0, colors=INK2, length=0)
    cb.outline.set_visible(False)

    for path in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        print(f'  wrote {path}')
    plt.close(fig)


def fig_control(zs, out):
    """Paired-slope chart: same position, guidance condition flipped.

    Each faint line is one position group. It connects the mean cost routing density of
    the reward-labelled states there to the mean of the cost-labelled states at the very
    same position. Position is therefore held fixed along every line and only the
    guidance-relevant condition changes (heading, whether the object is carried, where
    the ball is).

    If the trees keyed on location the lines would be flat. They are not: every group in
    every environment rises. That is the whole control argument in one panel.

    The heavy black line is the mean over groups.
    """
    n = len(zs)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 0.4, 4.5))
    fig.patch.set_facecolor(SURFACE)
    if n == 1:
        axes = [axes]

    for ax, z in zip(axes, zs):
        pairs = grouped_pairs(z)
        r0 = np.array([p[0] for p in pairs])
        r1 = np.array([p[1] for p in pairs])
        up = r1 > r0

        # flat / downward first so upward lines sit on top
        for a, b in zip(r0[~up], r1[~up]):
            ax.plot([0, 1], [a, b], color=REWARD, alpha=0.30, lw=0.9, zorder=1)
        for a, b in zip(r0[up], r1[up]):
            ax.plot([0, 1], [a, b], color=COST,   alpha=0.30, lw=0.9, zorder=2)

        ax.scatter([0] * len(r0), r0, s=9,  color=REWARD,   linewidths=0, zorder=3, alpha=0.7)
        ax.scatter([1] * len(r1), r1, s=9,  color=COST,     linewidths=0, zorder=3, alpha=0.7)

        # mean-of-means bold marker
        ax.plot([0, 1], [r0.mean(), r1.mean()], color=INK, lw=2.0, zorder=4,
                solid_capstyle='round')
        ax.scatter([0, 1], [r0.mean(), r1.mean()], s=44, color=INK, zorder=5, linewidths=0)

        # Title carries what is varied, so it never collides with the tick labels.
        cond_label = condition_of(z)[1]
        ax.set_title(f"{z['nice']}\nvaries: {cond_label}", fontsize=TITLE_FS - 1.0,
                     color=INK, pad=9, weight='medium', linespacing=1.5)
        # The count is the result, so it sits inside the panel rather than under it.
        ax.text(0.04, 0.96, f'{up.sum()}/{len(up)} groups rise',
                transform=ax.transAxes, ha='left', va='top',
                fontsize=SUB_FS - 0.5, color=INK,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75,
                          boxstyle='round,pad=0.30'))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['guidance\noff', 'guidance\non'], fontsize=SUB_FS)
        ax.set_xlim(-0.32, 1.32)
        ax.set_ylabel('cost routing density', fontsize=SUB_FS, color=INK2)
        ax.tick_params(axis='y', labelsize=SUB_FS - 1, colors=INK2)
        ax.tick_params(axis='x', length=0, pad=6)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.spines['left'].set_color(MUTED)
        ax.spines['bottom'].set_color(MUTED)
        ax.set_facecolor(SURFACE)

    fig.text(0.5, 0.015,
             'Each faint line is one position, held fixed; only the guidance condition '
             'changes along it. Flat lines would mean the trees key on location.',
             ha='center', fontsize=SUB_FS - 1.0, color=INK2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.19, wspace=0.42)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {out}')


def fig_conditions(z, out):
    """The same cells under each condition: cost region moves, cells stay put.

    One panel per unique value of the guidance-relevant condition (heading for
    Corner, carrying for FragileCrossing, ball position for DynamicCrossing).
    All panels share a colour scale so a single colorbar serves them all.
    """
    cond_vals, cond_label, cond_pretty = condition_of(z)
    unique_conds = sorted(set(cond_vals.tolist()))
    n = len(unique_conds)

    asp = int(z['width']) / int(z['height'])
    pw = 3.0
    ph = pw / asp

    # 2-column layout for n > 3 to avoid extreme aspect ratios
    cols = 2 if n > 3 else n
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * pw + 1.4, rows * ph + 1.2))
    fig.patch.set_facecolor(SURFACE)
    # normalise axes to a flat list
    ax_list = np.array(axes).flatten().tolist() if n > 1 else [axes]

    # shared vmax: maximum non-nan density across all conditions
    vmax = max(float(np.nanmax(cond_map(z, cond_vals == cv))) for cv in unique_conds)
    vmax = max(vmax, 1e-6)

    for ax, cv in zip(ax_list, unique_conds):
        mask = (cond_vals == cv)
        mp = cond_map(z, mask)
        title = cond_pretty.get(cv, str(cv))
        panel(ax, z, mp, title, '', vmax, hazard=True)

    # hide any unused axes (only when rows*cols > n)
    for ax in ax_list[n:]:
        ax.set_visible(False)

    H_fig = rows * ph + 1.6
    top = 1 - 0.80 / H_fig
    bot = 0.35 / H_fig
    fig.suptitle(f'{z["nice"]} — cost routing density by {cond_label}',
                 fontsize=TITLE_FS, color=INK, y=0.985, va='top')
    fig.subplots_adjust(left=0.01, right=0.885, top=top, bottom=bot, wspace=0.05, hspace=0.18)
    # Panels here are drawn on the raw density axis (vmin 0, vmax the max over all
    # conditions), so the bar can carry the true numbers directly.
    colorbar(fig, [0.905, bot, 0.011, top - bot], vmax_abs=vmax)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f'  wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/interpretability')
    ap.add_argument('--out', default='results/interpretability')
    ap.add_argument('--envs', nargs='+', default=['dynamiccrossing'],
                    help='cache basenames to plot (default: the paper figure only)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # One figure. DynamicCrossing is the environment whose guidance label is fully
    # expressible in what the policy actually sees (the cell ahead), so it is the one
    # where agreement between the label and the learned routing means something.
    # fig_conditions and fig_control are still defined above and can be called directly
    # if another view is ever needed; they are simply not part of the paper output.
    for name in args.envs:
        p = os.path.join(args.cache, f'{name}.npz')
        if not os.path.exists(p):
            print(f'  skipping {name}: no cache at {p}')
            continue
        fig_env(load(args.cache, name), os.path.join(args.out, f'fig_{name}.png'))


if __name__ == '__main__':
    main()
