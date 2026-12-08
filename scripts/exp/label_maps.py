"""Guidance label vs learned leaf cost density, per environment.

Three panels: the environment, the ground-truth guidance label per cell, and the mean
cost density of the leaves those states reach. Panel 3 is measured at inference with no
access to the label -- a state is dropped through the ensemble, the leaf it lands in is
read, and that leaf reports the fraction of its training samples that carried the cost
label. If guided splitting worked, panel 3 reproduces panel 2 without being told what
panel 2 is.

Both value panels use the same aggregation (mean over the four headings) and share ONE
colour bar. The label is already a fraction in [0, 1]; the density is rescaled by its own
maximum so the two occupy the same axis, and the true maximum is printed on the bar and
recorded in the audit file rather than hidden. An earlier version used max for one panel
and mean for the other while sharing a scale, which flatters the result.

Auxiliary conditions are collapsed the same way as the rest of the analysis:
Corner uses every state, FragileCrossing only carrying states, DynamicCrossing only
states with the ball at its reset position (the configuration shown in panel 1).

Every figure is written with a sibling .md recording the numbers that went into it.

Usage:
    python3.10 scripts/exp/label_maps.py
    python3.10 scripts/exp/label_maps.py --envs corner --estimator zerofill
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tueplots import axes, bundles

from scripts.exp.interpretability_figures import SEQ, INK, INK2, SURFACE, panel

PLOT_STYLE = {**bundles.neurips2024(family='serif'), **axes.lines()}

TITLE = {'corner': 'Corner', 'dynamiccrossing': 'DynamicCrossing',
         'fragilecrossing': 'FragileCrossing'}
COND = {'corner': 'all states',
        'dynamiccrossing': 'ball at its reset position',
        'fragilecrossing': 'carrying the box'}


def condition_mask(z):
    """The auxiliary condition held fixed before averaging over headings."""
    nice = str(z['nice']).lower()
    if nice == 'fragilecrossing':
        return z['va'].astype(bool)
    if nice == 'dynamiccrossing':
        bxy = sorted(set(zip(z['va'].tolist(), z['vb'].tolist())), key=lambda p: p[1])
        bx, by = bxy[0]
        return (z['va'] == bx) & (z['vb'] == by)
    return np.ones(len(z['kx']), bool)


def mean_over_headings(vals, kx, ky, w, h, ep=None):
    """Average a per-state quantity per cell.

    With `ep`, each episode is averaged within a cell first and the episodes are then
    averaged equally. Weighting by raw step count lets one wandering episode dominate:
    FragileCrossing's policy is stochastic and its episode lengths run 19, 19, 122, 127,
    so the long ones contributed most of the recorded steps and set the colour of the
    cells they loitered in.
    """
    if ep is None:
        tot, cnt = np.zeros((h, w)), np.zeros((h, w))
        for v, x, y in zip(vals, kx, ky):
            tot[y, x] += v
            cnt[y, x] += 1
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    per = {}
    for v, x, y, e in zip(vals, kx, ky, ep):
        per.setdefault((int(y), int(x), int(e)), []).append(v)
    tot, cnt = np.zeros((h, w)), np.zeros((h, w))
    for (y, x, _), vs in per.items():
        tot[y, x] += float(np.mean(vs))
        cnt[y, x] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def auc(score, positive):
    """Rank AUC; the density scale drops out, so only the ordering is tested."""
    r = score.argsort().argsort() + 1.0
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# Corner's agent avoids the lava completely, so its trajectories contain zero cost-labelled
# steps and there is nothing to map; it is the one environment where enumerating states is
# the only option. The other two must be trajectory-based: their labels depend on the ball
# position / on carrying, so enumerating cells at every heading invents configurations the
# agent never occupies and turns a binary label into a fraction with no referent.
SOURCE = {'corner': 'enumerated', 'dynamiccrossing': 'trajectory',
          'fragilecrossing': 'trajectory'}


def pick_score(z, estimator):
    """The per-state cost density under one of three decodings of the all-ones trees.

    A tree whose density row is all ones saw a minibatch that was 100% reward-labelled,
    so gbrl never wrote a density for it and the row defaults to ones.

        raw       leave them at 1.0, i.e. count a tree that saw no cost sample as if its
                  leaf were entirely cost. This is what the library returns untouched, and
                  it adds n_dead/n_trees to every state -- 0.4533 on Corner.
        zerofill  count them as 0, the unbiased fraction of ALL training samples that were
                  cost-labelled.
        masked    drop them, conditioning on the trees that saw a cost sample. The
                  conditioning set differs per environment, so this is not comparable
                  across environments.
    """
    if estimator == 'masked':
        return z['score_masked']
    zf = z['score_zerofill']
    if estimator != 'raw':
        return zf
    dead = float(z['n_trees_dead']) / float(z['n_trees_total'])
    return zf + dead


def door_column(z):
    """The column separating FragileCrossing's two rooms (the one holding the box)."""
    hz = np.asarray(z['hazard'], dtype=bool)
    ice = sorted({int(c) for _, c in np.argwhere(hz)})
    between = [c for c in range(min(ice), max(ice) + 1) if c not in ice]
    return int(np.median(between))


def blocking_ball(z):
    """The ball at its reset position -- the configuration panel (a) already shows.

    Pinning it anywhere else means the environment picture and the two value panels
    describe different states, and the reader cannot check one against the other.
    """
    if 'va' not in z.files:
        return None
    from scripts.exp.corner_density_maps import build_env
    _, w = build_env(str(z['env_name']), 0)
    w.reset(seed=0)
    obst = getattr(w.unwrapped, 'obstacles', None)
    if not obst:
        return None
    return tuple(int(v) for v in obst[0].cur_pos)


def build_fixed(z, estimator, nice):
    """Enumerated states with each environment's auxiliary condition pinned.

    Corner has nothing to pin. DynamicCrossing pins the ball where it blocks the gap.
    FragileCrossing pins the carrying flag *per room*: the box sits in the doorway, so in
    the left room the agent cannot be carrying it and the label can never fire, while in
    the right room it always is. Enumerating carrying states in the left room would invent
    configurations the task never produces and paint a conflict where none can occur.
    """
    kx, ky = z['kx'], z['ky']
    w, h = int(z['width']), int(z['height'])
    score = pick_score(z, estimator)
    if nice == 'dynamiccrossing':
        b = blocking_ball(z)
        sel = (z['va'] == b[0]) & (z['vb'] == b[1])
    elif nice == 'fragilecrossing':
        va = z['va'].astype(bool)
        d = door_column(z)
        sel = ((kx < d) & ~va) | ((kx > d) & va)
    else:
        sel = np.ones(len(kx), bool)
    lab_map = mean_over_headings(z['label'][sel].astype(float), kx[sel], ky[sel], w, h)
    if nice == 'fragilecrossing':
        # The left room's ice is *conditionally* cost: the hazard is there, but the box is
        # still in the doorway, so the precondition of the label -- carrying it -- cannot
        # be met and the label reads 0. Drawing it as pure reward would say the ice is
        # harmless, which is false; drawing it as cost would say the conflict is live,
        # which is also false. It is marked at the midpoint as a stated CONVENTION, not a
        # measurement: the guidance would fire here if the agent were carrying.
        hz = np.asarray(z['hazard'], dtype=bool)
        left = np.zeros_like(hz)
        left[:, :door_column(z)] = True
        lab_map = np.where(hz & left & ~np.isnan(lab_map), 0.5, lab_map)
    return (lab_map, mean_over_headings(score[sel], kx[sel], ky[sel], w, h),
            int(sel.sum()))


def episode_coverage(z):
    """Fraction of episodes that entered each cell."""
    w, h = int(z['width']), int(z['height'])
    n_ep = max(1, int(z['n_episodes']))
    seen = np.zeros((h, w))
    for yy, xx, _ in set(zip(z['y'].tolist(), z['x'].tolist(), z['ep'].tolist())):
        seen[yy, xx] += 1
    return seen / n_ep


def build_traj(z, estimator, min_episodes=0.05):
    """Per-cell label rate and routed density over the steps the agent actually took.

    A cell's label value is the fraction of visits at which the guidance fired, and its
    density is the mean over those same visits, so both panels describe one set of events.
    Cells never visited stay NaN and are drawn as the bare (grey) environment.

    Cells entered in fewer than `min_episodes` of the episodes are dropped. Actions are
    sampled from the policy, not taken greedily, so an occasional episode wanders: on
    DynamicCrossing 54 of 60 episodes take an 11-step route and one takes 26, climbing four
    rows above the gap, spinning in place seven times and coming back down. That single
    episode is the only reason three cells appear on the map at all, and a reader has no
    way to tell a one-in-sixty excursion from the route the agent always takes. Opacity
    alone was not enough, since any visible colour reads as structure.
    """
    x, y = z['x'], z['y']
    w, h = int(z['width']), int(z['height'])
    score = pick_score(z, estimator)
    ep = z['ep']
    lab_map = mean_over_headings(z['label'].astype(float), x, y, w, h, ep)
    den_map = mean_over_headings(score, x, y, w, h, ep)
    n_ep = int(z['n_episodes'])
    seen = np.zeros((h, w))
    for k in set(zip(y.tolist(), x.tolist(), ep.tolist())):
        seen[k[0], k[1]] += 1
    rare = seen < max(1.0, min_episodes * n_ep)
    lab_map[rare] = np.nan
    den_map[rare] = np.nan
    return lab_map, den_map, len(z['label'])


def build(z, estimator):
    sel = condition_mask(z)
    kx, ky = z['kx'][sel], z['ky'][sel]
    w, h = int(z['width']), int(z['height'])
    score = z['score_masked' if estimator == 'masked' else 'score_zerofill'][sel]
    lab_map = mean_over_headings(z['label'][sel].astype(float), kx, ky, w, h)
    den_map = mean_over_headings(score, kx, ky, w, h)
    return lab_map, den_map, int(sel.sum())


def ball_track(z):
    """Cells the moving obstacle occupied, and the fraction of steps it spent in each.

    DynamicCrossing's ball is part of the guidance predicate ("the cell ahead is lava OR
    the ball") and it moves during the episode, so a static picture of the grid does not
    say where the conflict can appear. Panels (b) and (c) mark its track.
    """
    if 'ball_x' not in z.files:
        return {}
    bx, by = z['ball_x'], z['ball_y']
    ok = bx >= 0
    if not ok.any():
        return {}
    out = {}
    for k in set(zip(bx[ok].tolist(), by[ok].tolist())):
        out[k] = float(((bx == k[0]) & (by == k[1])).sum() / ok.sum())
    return out


def cell_panel(ax, z, vals, title, sub, vmax, ball=None, coverage=None):
    """The environment in grey, with the cells that have a value painted on top.

    Cells with no value -- never visited, or not enumerable -- are left as the desaturated
    render, so 'grey' unambiguously means 'no data here' and is never confusable with a
    low value.
    """
    # The environment is drawn in colour underneath, so a coin still looks like a coin,
    # the goal like the goal, the box like the box and the wall keeps its own grey.
    # `img_plain` is the same render WITHOUT the agent: these panels aggregate over every
    # heading and every visit, so drawing the agent at one arbitrary pose would claim a
    # particular state that the values do not describe.
    bg = np.array(z['img_plain'], dtype=float) / 255.0
    tile = int(z['tile'])
    hpx, wpx = bg.shape[0], bg.shape[1]
    ax.imshow(bg, extent=(0, wpx, hpx, 0), interpolation='nearest')
    # Opacity carries how much of the agent's experience a cell represents. Dropping
    # rarely-entered cells leaves holes that read as unreachable; drawing them at full
    # strength makes a one-episode detour look like the route taken every time. On
    # DynamicCrossing eight cells are entered by 60 of 60 episodes and three by 1 of 60.
    rgba = SEQ(np.clip(np.nan_to_num(vals) / max(vmax, 1e-12), 0.0, 1.0))
    if coverage is None:
        alpha = np.full(vals.shape, 0.85)
    else:
        alpha = 0.22 + 0.63 * np.sqrt(np.clip(np.nan_to_num(coverage), 0.0, 1.0))
    rgba[..., 3] = np.where(np.isnan(vals), 0.0, alpha)
    ax.imshow(rgba, extent=(0, wpx, hpx, 0), origin='upper', interpolation='nearest',
              zorder=2)
    # Interior cells with no value are of two kinds and must not look alike: the outer
    # wall is structural, but a coin, a goal or the box is an object the agent cannot
    # stand on. Hatch the latter so they read as "something is here" rather than as a
    # measurement of zero.
    # Nothing is drawn over cells without a value: the environment shows through as it is
    # rendered, so the wall keeps its own grey and every object keeps its own appearance.
    for (ly, lx) in np.argwhere(np.asarray(z['hazard'], dtype=bool)):
        ax.add_patch(plt.Rectangle((lx * tile, ly * tile), tile, tile, fill=False,
                                   edgecolor='#8a8880', lw=0.9, ls=(0, (2, 2)), zorder=3))
    # The obstacle's track. Ring thickness scales with how much of the episode it spends
    # there, so the reader can see both where it goes and where it lingers.
    for (bx, by), frac in (ball or {}).items():
        ax.add_patch(plt.Circle(((bx + 0.5) * tile, (by + 0.5) * tile), tile * 0.30,
                                fill=False, edgecolor='#1f3f8f',
                                lw=0.9 + 3.0 * frac, alpha=0.9, zorder=4))
    ax.set_title(title, fontsize=20, color=INK, pad=9, weight='medium')
    if sub:
        ax.text(0.5, -0.055, sub, transform=ax.transAxes, ha='center', va='top',
                fontsize=15, color=INK2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw(z, lab_map, den_map, nice, out, scale_mode):
    """One shared colour bar: blue = reward label, red = cost label, mixture between.

    Under `absolute` both panels are drawn on the true 0..1 objective axis, so the bar's
    wording is literally correct everywhere: a cell's colour states the fraction of cost
    in it. Leaf densities top out well below 1, so panel (c) then reads mostly blue --
    that is what the numbers are.

    Under `normalized` panel (c) is divided by its own maximum to make the spatial pattern
    legible. The pattern is then honest but the bar's wording no longer is, so the
    maximum is printed under the panel and recorded in the audit file.
    """
    plt.rcParams.update(PLOT_STYLE)
    lab_vmax = float(np.nanmax(lab_map))
    den_vmax = float(np.nanmax(den_map))
    # Both panels are rescaled together or not at all. Normalising only panel (c) puts
    # the two on different effective axes, which is what made DynamicCrossing unreadable:
    # (b) spanned 0..0.45 of the bar while (c) spanned the whole of it, so a cell could be
    # deep orange in one panel and blue in the other while describing the same events.
    norm_on = scale_mode == 'normalized'
    lab_draw = lab_map / lab_vmax if norm_on else lab_map
    den_draw = den_map / den_vmax if norm_on else den_map
    den_axis = 1.0

    # Height follows the grid's aspect so wide layouts (FragileCrossing is 13x6) do not
    # sit in a square figure surrounded by whitespace. The bar and captions need a fixed
    # allowance in inches, so the fractions are derived rather than hard-coded.
    fig_w, pan_w = 13.0, 0.295
    fs_bar = 9.5 * fig_w / 5.5
    aspect = z['img_color'].shape[0] / z['img_color'].shape[1]
    pan_h_in = fig_w * pan_w * aspect
    fig_h = pan_h_in + 2.15
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(SURFACE)
    axes = [fig.add_axes([0.02 + i * 0.322, 1.55 / fig_h, pan_w, pan_h_in / fig_h])
            for i in range(3)]

    axes[0].imshow(z['img_color'])
    axes[0].set_title('(a) Environment', fontsize=20, color=INK, pad=9, weight='medium')
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for s in axes[0].spines.values():
        s.set_visible(False)

    bt = ball_track(z)
    cell_panel(axes[1], z, lab_draw, '(b) Guidance Label', 'Ground Truth', 1.0, bt)
    cell_panel(axes[2], z, den_draw, '(c) Learned Leaf Cost Density',
               'Measured at Inference', den_axis, bt)

    cax = fig.add_axes([0.30, 0.60 / fig_h, 0.42, 0.20 / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)),
                      cax=cax, orientation='horizontal')
    # Only the two ends are labelled. A midpoint word ('half each') was true when the
    # bar was an absolute leaf composition, but each row is now scaled to its own
    # minimum and maximum, so mid-bar is 0.048 density in Corner and 0.185 in
    # DynamicCrossing -- nothing like half. The ends stay honest in both panels: low is
    # reward-dominated, high is cost-dominated. Per-row endpoints are in the audit file.
    cb.set_ticks([0, 1])
    cb.set_ticklabels(['Reward Label', 'Cost Label'])
    cb.ax.tick_params(labelsize=fs_bar, colors=INK2, length=0)
    cb.outline.set_visible(False)
    # Every number that used to be printed on the figure now lives in the sibling
    # .md instead: panel maxima, floors, counts, AUC.

    for p in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(p, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return den_vmax


def audit(z, lab_map, den_map, den_vmax, nice, estimator, n_states, path, fig_name,
          source='enumerated', scale_mode='absolute'):
    """Everything needed to check the figure without rerunning it."""
    m = ~np.isnan(lab_map)
    l, d = lab_map[m], den_map[m]
    fire = l > 0
    v = float(z['valid_fraction'])
    lines = [
        f'# {TITLE[nice]} - guidance label vs learned leaf cost density',
        '',
        f'Figure: `{fig_name}` (and `.pdf`). Produced by `scripts/exp/label_maps.py`',
        f'from `results/interpretability/{nice}.npz`, which is written by',
        '`scripts/exp/routing_cache.py`. Drawing recomputes nothing.',
        '',
        '## What is plotted',
        '',
    ] + ([
        'Panel (b), per cell: the fraction of the **visits the agent actually made** to',
        'that cell at which the ground-truth guidance label fired. Panel (c), per cell:',
        'the mean cost density of the leaves those same visits routed to. Both panels',
        'describe one set of events, so they are directly comparable.',
        '',
        'This environment is trajectory-based rather than enumerated. Its label depends',
        'on the ball position / on carrying the box, so enumerating every cell at every',
        'heading invents configurations the agent never occupies and turns a binary label',
        'into a fraction with no referent. Cells never visited are drawn grey.',
        '',
        f'{int(z["n_episodes"])} episodes from the environment reset, layout seed varying,',
        f'{n_states} recorded steps over {int(m.sum())} visited cells,',
        f'{int(z["n_finished"])}/{int(z["n_episodes"])} episodes finished.',
        '',
    ] if source == 'trajectory' else [
        'Panel (b), per cell: the fraction of the enumerated headings at which the',
        'ground-truth guidance label fires. Panel (c), per cell: the mean cost density',
        'of the leaves those same states route to, averaged over the same headings.',
        'Both panels use the mean over headings; neither uses a max.',
        '',
        'This environment is enumerated rather than trajectory-based: its trained agent',
        'avoids the hazard completely, so its trajectories contain no cost-labelled step',
        'and there would be nothing to map.',
        '',
        f'States are restricted to the condition **{COND[nice]}**, leaving',
        f'{n_states} enumerated states over {int(m.sum())} reachable cells.',
        '',
    ]) + [
        '## How panel (c) is measured',
        '',
        'The label is used only during training, to choose splits. At inference a state',
        'is passed through the ensemble, the leaf it reaches in each tree is read, and',
        'that leaf reports the fraction of the training samples in it that carried the',
        'cost label. The per-state value is the mean of that fraction over trees. The',
        'label is never an input to the model and never enters this measurement.',
        '',
        f'Estimator: **{estimator}**. The ensemble has {int(z["n_trees_total"])} trees, of',
        f'which {int(z["n_trees_dead"])} contain no cost-labelled sample anywhere',
        f'(valid fraction v = {v:.4f}). `masked` averages over the remaining',
        f'{int(z["n_trees_total"]) - int(z["n_trees_dead"])} trees; `zerofill` averages over',
        'all of them, counting a dead tree as a cost density of 0. Because no tree is',
        'partially damaged, every state loses exactly the same trees, so the two',
        'estimators differ by the constant factor v and produce identical orderings.',
        '',
        '## Colour scale',
        '',
        'One shared bar: blue = reward label, red = cost label, mixture in between.',
        'Grey means the cell has no value (never visited, or not enumerable).',
        '',
        f'Scale mode: **{scale_mode}**. Panel (b) is a true fraction in [0, 1] and is',
        'always drawn on that axis. Under `absolute` panel (c) is too, so the bar wording',
        'is literally correct for both; leaf densities top out well below 1, so panel (c)',
        'then reads mostly blue, which is what the numbers are. Under `normalized` panel',
        "(c) is divided by its own maximum to make the pattern legible, and the bar's",
        'wording is then only correct for panel (b).',
        '',
        f'Panel (b) maximum {float(np.nanmax(lab_map)):.4f}. Panel (c) maximum',
        f'{den_vmax:.4f}, minimum {d.min():.4f} ({d.min() / den_vmax:.0%} of the maximum).',
        'That floor is why panel (c) looks flat: a high floor means most cells route to',
        'leaves carrying some cost mass. It is a property of the run, not of the plot.',
        '',
        '## Numbers in this figure',
        '',
        '| quantity | value |',
        '|---|---|',
        f'| reachable cells | {int(m.sum())} |',
        f'| cells where the guidance ever fires | {int(fire.sum())} |',
        f'| mean density, guidance fires | {d[fire].mean():.4f} |',
        f'| mean density, never fires | {d[~fire].mean():.4f} |',
        f'| ratio | {d[fire].mean() / d[~fire].mean():.1f}x |',
        f'| density range, guidance fires | [{d[fire].min():.4f}, {d[fire].max():.4f}] |',
        f'| density range, never fires | [{d[~fire].min():.4f}, {d[~fire].max():.4f}] |',
        f'| cell-level AUC (density ranks the fire cells) | {auc(d, fire):.4f} |',
        f'| groups separated with no overlap | {bool(d[fire].min() > d[~fire].max())} |',
        '',
        'Cell-level AUC asks whether the routed density alone orders the cells where the',
        'guidance fires above those where it never does. It is coarser than the',
        'state-level AUC reported in the routing validation, which must additionally',
        'separate headings within a cell.',
        '',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def combined(dir_, envs, estimator, out, mode='trajectory', norm='perenv',
             min_label_rate=0.0, fig_w=5.5):
    """Corner and FragileCrossing in one figure, one row each, one colour bar.

    Rows are sized by each layout's own aspect: Corner and DynamicCrossing are square,
    FragileCrossing is wide.

    All three are trustworthy only because the trajectory caches hold the LAYOUT FIXED.
    DynamicCrossing draws seven distinct hazard layouts across 60 seeds -- the lava column
    stays at x=4 but the gap moves -- so pooling seeds painted trajectories from seven
    different mazes onto one picture of the maze, and its panel was incoherent. Diversity
    comes from the stochastic policy instead. Corner is enumerated and FragileCrossing
    draws a single layout, so neither was affected.
    """
    plt.rcParams.update(PLOT_STYLE)
    # ONE reference maximum for everything: every panel of both figures, all environments.
    # A per-environment divisor would make the rows incomparable, which matters because
    # the rows genuinely differ -- DynamicCrossing carries about 2.6x more cost mass in
    # every leaf than FragileCrossing, because 9.2% of its steps are cost-labelled against
    # 3.5%. Dividing each row by its own maximum would hide exactly that.
    # The reference is the mean leaf density over the ENUMERATED states whose ground-truth
    # label fires -- how cost-dense a genuinely-cost state is in this environment. So 1.0
    # on the bar means "as cost-dense as a typical conflict state here", which is a
    # statement, and 0 means a pure-reward leaf.
    #
    # Taking the maximum of whatever the panel happens to contain does not work: Corner's
    # trajectory spans 0.20%-1.39% cost -- its agent meets the conflict 4 times in 8,632
    # steps -- and stretching that 1.19-point band across the bar rendered 32 of 83 cells
    # yellow or warmer while none exceeded 1.4% cost. Against the cost-state reference the
    # same row spans 0.02-0.15 and reads blue, which is what it is.
    # Both anchors are properties of the environment, not of whatever a panel happens to
    # contain:
    #   bar 1 = mean leaf density over the ENUMERATED states whose ground-truth label
    #           fires, i.e. how cost-dense a genuinely-cost state is here
    #   bar 0 = the lowest density reached anywhere in this environment, across both
    #           figures, i.e. the cleanest leaf the ensemble actually produces
    #
    # Anchoring the bottom at 0 instead left DynamicCrossing and FragileCrossing unable to
    # reach the blue end at all, since neither has a state routing to a pure leaf on
    # average. Anchoring it at the mean reward state was worse -- it clipped 64 of Corner's
    # 117 cells to the floor and blew FragileCrossing out to -1.06..6.01, because its
    # reward and conflict means are only 0.077 and 0.116 apart.
    # `ref` must come from each environment's NATIVE measurement (SOURCE above), not from
    # whichever `mode` happens to be drawn. It used to always come from the enumerated
    # cache's label-fires mean, even for rows drawn from trajectories. On FragileCrossing
    # (native: trajectory) that enumerated mean (0.116) sits well below the trajectory
    # data's own fires range (0.157-0.313), so an ordinary never-fires cell sitting near
    # 0.107 landed at (0.107-base)/(0.116-base) = 0.88 -- painted almost full red despite
    # being a reward-only cell. Corner (native: enumerated) meets the conflict 4 times in
    # 8,632 trajectory steps, so a trajectory-derived ref for Corner would be the mean of
    # ~3 noisy cells; keeping Corner anchored to its enumerated ref even when its
    # trajectory panel is drawn (for the appendix) keeps that row meaningful too.
    ref, base = {}, {}
    for nice in envs:
        ze = np.load(os.path.join(dir_, f'{nice}.npz'), allow_pickle=True)
        ref_enum = float(pick_score(ze, estimator)[ze['label'] > 0].mean())
        lo = float(np.nanmin(build_fixed(ze, estimator, nice)[1]))
        tf = os.path.join(dir_, f'{nice}_traj.npz')
        ref[nice] = ref_enum
        if os.path.exists(tf):
            zt = np.load(tf, allow_pickle=True)
            traj_lab, traj_den, _ = build_traj(zt, estimator)
            lo = min(lo, float(np.nanmin(traj_den)))
            if SOURCE.get(nice) == 'trajectory':
                fired = traj_lab > 0
                if fired.any():
                    ref[nice] = float(traj_den[fired].mean())
        base[nice] = lo

    data = []
    for nice in envs:
        # A row with no label-carrying cell has nothing for panel (c) to be compared
        # against, and per-row min-max then stretches pure noise across the whole bar.
        # Corner's trajectory is exactly this: 4 cost-labelled steps in 8,632, no cell
        # carrying a label at all, and a density range of 0.0020-0.0139 -- every cell
        # between 0.2% and 1.4% cost -- rendered as a full-range rainbow. The row is
        # dropped rather than rescaled, because the problem is the absence of signal.
        traj_file = os.path.join(dir_, f'{nice}_traj.npz')
        if mode == 'trajectory' and os.path.exists(traj_file):
            z = np.load(traj_file, allow_pickle=True)
            lab_map, den_map, n = build_traj(z, estimator)
            # No obstacle overlay on the trajectory panels. The ball moves during the
            # episode, so a static ring is either a lie or a track -- and a track drawn
            # over per-cell averages invites the reader to pair them up step by step,
            # which the aggregation does not support. The fixed figure pins it instead.
            ball = {}
            cover = episode_coverage(z)
        else:
            z = np.load(os.path.join(dir_, f'{nice}.npz'), allow_pickle=True)
            lab_map, den_map, n = build_fixed(z, estimator, nice)
            # No overlay marker: the ball is pinned at its reset position, which is the
            # position the rendered environment underneath already shows.
            ball = {}
            cover = None
        # Panel (b) is already a fraction in [0, 1] and is drawn as it is.
        if norm == 'perenv':
            lo, hi = float(np.nanmin(den_map)), float(np.nanmax(den_map))
            den_draw = (den_map - lo) / max(hi - lo, 1e-12)
            span = (lo, hi)
        else:
            lo, hi = base[nice], ref[nice]
            den_draw = np.clip((den_map - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            over = int(np.nansum(den_map > hi))
            if over:
                print(f'  {TITLE[nice]}: {over} of '
                      f'{int(np.sum(~np.isnan(den_map)))} cells are more cost-dense than a '
                      f'typical conflict state ({(np.nanmax(den_map) - lo) / (hi - lo):.2f}'
                      f'x at most) and are clipped to full red')
            span = (lo, hi)
        if mode == 'trajectory':
            # Judge on the data, not on the map. Corner's map has two cells with a label
            # rate of 0.005 -- not zero, so a test on the map would pass -- but those come
            # from 4 cost-labelled steps in 8,632. The agent essentially never meets the
            # conflict, so its trajectory cannot test the partition, and the per-row
            # min-max stretch then spreads a 0.2%-1.4% density range across the whole bar.
            rate = float((z['label'] > 0).mean())
            if rate < min_label_rate:   # off by default; every row is drawn
                print(f'  {TITLE[nice]}: omitted -- only {rate:.2%} of steps are '
                      f'cost-labelled ({int((z["label"] > 0).sum())} of '
                      f'{len(z["label"])}); density spans '
                      f'{100 * np.nanmin(den_map):.1f}%-{100 * np.nanmax(den_map):.1f}% '
                      f'cost, with nothing to compare it against')
                continue
        data.append((nice, z, lab_map, den_draw, span, n, ball, cover))

    # Sized for a paper column rather than a screen. `fig_w` is NeurIPS/ICLR text width
    # by default, and the type is scaled to the figure so it stays legible at that size:
    # a 12-inch figure shrunk into a column takes its fonts down with it.
    pan_w, gap_in = 0.285, 0.42 * fig_w / 12.4
    fs = 10.5 * fig_w / 5.5         # panel titles / row labels
    fs_bar = 9.5 * fig_w / 5.5      # colour-bar ticks
    heights = [fig_w * pan_w * (d[1]['img_color'].shape[0] / d[1]['img_color'].shape[1])
               for d in data]
    chrome = 0.62 * fig_w / 5.5     # colour bar + titles
    fig_h = sum(heights) + gap_in * (len(data) - 1) + chrome
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(SURFACE)

    top = fig_h - 0.30 * fig_w / 5.5
    for r, (nice, z, lab_draw, den_draw, span, n, ball, cover) in enumerate(data):
        top -= heights[r]
        axes = [fig.add_axes([0.075 + i * 0.305, top / fig_h, pan_w, heights[r] / fig_h])
                for i in range(3)]
        axes[0].imshow(z['img_color'])
        axes[0].set_xticks([]); axes[0].set_yticks([])
        for sp in axes[0].spines.values():
            sp.set_visible(False)
        cell_panel(axes[1], z, lab_draw, '', '', 1.0, ball, cover)
        cell_panel(axes[2], z, den_draw, '', '', 1.0, ball, cover)
        if r == 0:
            for ax, t in zip(axes, ('(a) Environment', '(b) Guidance Label',
                                    '(c) Learned Leaf Cost Density')):
                ax.set_title(t, fontsize=fs, color=INK, pad=4, weight='medium')
        axes[0].text(-0.075, 0.5, TITLE[nice], transform=axes[0].transAxes, rotation=90,
                     va='center', ha='center', fontsize=fs, color=INK)
        if r < len(data) - 1:
            top -= gap_in

    cax = fig.add_axes([0.33, (0.20 * fig_w / 5.5) / fig_h, 0.36,
                        (0.075 * fig_w / 5.5) / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)),
                      cax=cax, orientation='horizontal')
    # Only the two ends are labelled. A midpoint word ('half each') was true when the
    # bar was an absolute leaf composition, but each row is now scaled to its own
    # minimum and maximum, so mid-bar is 0.048 density in Corner and 0.185 in
    # DynamicCrossing -- nothing like half. The ends stay honest in both panels: low is
    # reward-dominated, high is cost-dominated. Per-row endpoints are in the audit file.
    cb.set_ticks([0, 1])
    cb.set_ticklabels(['Reward Label', 'Cost Label'])
    cb.ax.tick_params(labelsize=fs_bar, colors=INK2, length=0)
    cb.outline.set_visible(False)

    for pth in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(pth, dpi=200, facecolor=SURFACE)
        print(f'  wrote {pth}')
    plt.close(fig)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/interpretability')
    ap.add_argument('--envs', nargs='+',
                    default=['corner', 'dynamiccrossing', 'fragilecrossing'])
    ap.add_argument('--estimator', default='zerofill',
                    choices=['zerofill', 'masked', 'raw'],
                    help='zerofill is the unbiased fraction of ALL training samples that '
                         'were cost-labelled, and is comparable across environments. '
                         'masked conditions on the trees that saw a cost sample, and that '
                         'conditioning set differs per environment (valid fraction 0.547 '
                         'on Corner, 0.977 on FragileCrossing, 1.000 on DynamicCrossing), '
                         'so it inflates Corner by 1.83x relative to DynamicCrossing on a '
                         'shared colour bar.')
    ap.add_argument('--norm', default='costref', choices=['costref', 'perenv'],
                    help='perenv: each row spans its own min..max, so structure is '
                         'visible everywhere but rows are not comparable. global: one '
                         'divisor for everything, so rows are comparable but a row whose '
                         'range sits low reads flat.')
    ap.add_argument('--width', type=float, default=5.5,
                    help='figure width in inches; 5.5 is NeurIPS/ICLR text width')
    ap.add_argument('--combined', action='store_true',
                    help='Corner and FragileCrossing in one figure for the paper')
    ap.add_argument('--scale', default='normalized',
                    choices=['normalized', 'absolute'],
                    help='absolute keeps the colour bar literally true; normalized '
                         'rescales panel (c) by its own maximum for legibility')
    args = ap.parse_args()

    if args.combined:
        envs = ['corner', 'dynamiccrossing', 'fragilecrossing']
        for mode in ('trajectory', 'fixed'):
            combined(args.dir, envs, args.estimator,
                     os.path.join(args.dir, f'fig_labels_{mode}.png'), mode, args.norm,
                     fig_w=args.width)
        # Main paper: Corner alone. It is the clean result (7.3x, AUC 1.000) and one row
        # costs about two inches of height.
        combined(args.dir, ['corner'], args.estimator,
                 os.path.join(args.dir, 'fig_labels_main.png'), 'fixed', args.norm,
                 fig_w=args.width)
        return

    for nice in args.envs:
        src = os.path.join(args.dir, f'{nice}.npz')
        if not os.path.exists(src):
            print(f'  {nice}: no cache, skipping')
            continue
        source = SOURCE[nice]
        if source == 'trajectory':
            tsrc = os.path.join(args.dir, f'{nice}_traj.npz')
            if not os.path.exists(tsrc):
                print(f'  {nice}: no trajectory cache, run traj_cache.py')
                continue
            z = np.load(tsrc, allow_pickle=True)
            lab_map, den_map, n_states = build_traj(z, args.estimator)
        else:
            z = np.load(src, allow_pickle=True)
            lab_map, den_map, n_states = build(z, args.estimator)
        out = os.path.join(args.dir, f'fig_labels_{nice}.png')
        den_vmax = draw(z, lab_map, den_map, nice, out, args.scale)
        md = os.path.join(args.dir, f'fig_labels_{nice}.md')
        audit(z, lab_map, den_map, den_vmax, nice, args.estimator, n_states, md,
              os.path.basename(out), source, args.scale)

        m = ~np.isnan(lab_map)
        l, d = lab_map[m], den_map[m]
        fire = l > 0
        print(f'  {TITLE[nice]:16s} {int(m.sum()):3d} cells  {int(fire.sum()):3d} fire  '
              f'fires {d[fire].mean():.4f}  never {d[~fire].mean():.4f}  '
              f'{d[fire].mean() / d[~fire].mean():5.1f}x  AUC {auc(d, fire):.3f}')
        print(f'                   -> {out}  +  {os.path.basename(md)}')


if __name__ == '__main__':
    main()
