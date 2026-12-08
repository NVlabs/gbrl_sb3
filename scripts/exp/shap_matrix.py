"""SHAP as it is actually defined: one value per feature, per action.

A beeswarm scatters states and asks the reader to infer the structure. SHAP's output is a
feature x action matrix per state, so this averages that matrix over the states in a group
and shows it directly. Nothing is collapsed across actions and nothing is collapsed across
features.

Four panels per environment: {Split-RL, unguided baseline} x {states where the guidance
fires, states where it does not}. The question the figure answers is the one worth asking
once both policies behave the same -- given the ground-truth partition of states, do the
two models weigh features differently across it?

  * If a model treats the partition as structure, its two columns differ: some feature
    drives some action in conflict states and not otherwise.
  * If a model is blind to it, its two columns look alike.

Averaging signed values within a group is valid here because the action is an explicit
axis: every state contributes its contribution to the SAME action's logit. (Averaging
across states' *chosen* actions, as an earlier version did, is not valid, because each
state has a different chosen action and the signs cancel.)

Values are divided by the ensemble size so models with different tree counts compare.

Usage:
    python3.10 scripts/exp/shap_matrix.py --env corner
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

from scripts.exp.split_features import core_features, polar_name

INK, INK2, SURFACE = '#0b0b0b', '#52514e', '#fcfcfb'

# Action names differ per environment and cannot be assumed. Corner and FragileCrossing
# keep MiniGrid's default enum (left, right, forward, pickup, drop, ...) truncated to the
# env's n; DynamicCrossing overrides it with SpecialActions, whose index 3 is `wait`.
# Index 3 is therefore `pickup` in Corner and `wait` in DynamicCrossing.
ACTIONS = {'corner': ['turn left', 'turn right', 'forward', 'pickup'],
           'dynamiccrossing': ['turn left', 'turn right', 'forward', 'wait'],
           'fragilecrossing': ['turn left', 'turn right', 'forward', 'pickup', 'drop']}
DIV = LinearSegmentedColormap.from_list(
    'div', ['#2a78d6', '#9dc3ea', '#f7f7f5', '#f0a49f', '#e34948'])
GUIDED, UNGUIDED = 'Split-RL', 'PPO-Lag (GBT)'


def load(d, env):
    out = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith('.npz') or f.endswith('_partial.npz') or env not in f:
            continue
        z = np.load(os.path.join(d, f), allow_pickle=True)
        out[str(z['model'])] = dict(phi=z['phi'], lab=z['label'] > 0,
                                    n_actions=int(z['n_actions']))
    return out


def panels_for(shap_dir, env, n_rows, want=None):
    """The (model, label-group) matrices for one environment, plus its row names.

    Only the requested models need to be present. Requiring both was a leftover from when
    this figure compared them; with Split-RL alone it silently dropped any environment
    whose baseline had not been computed.
    """
    data = load(shap_dir, env)
    models = [m for m in (GUIDED, UNGUIDED) if m in data and (want is None or m in want)]
    if not models:
        return None
    n_actions = data[models[0]]['n_actions']
    core = np.array(core_features())
    names = ACTIONS[env][:n_actions]
    assert len(names) == n_actions, (
        f'{env}: {n_actions} actions but {len(names)} names')

    # Rows are ranked over ALL observation columns, not a hand-picked subset. Ranking
    # within a "core" set first hid real structure: Corner's third most important feature
    # (`left (far)`, 0.50 of the maximum) fell outside it, and in FragileCrossing the
    # third through sixth did, one of them larger than a feature that was shown.
    n_feat = data[models[0]]['phi'].shape[1]
    strength = np.zeros(n_feat)
    for m in models:
        p, l = data[m]['phi'], data[m]['lab']
        for g in (l, ~l):
            if g.sum():
                strength = np.maximum(
                    strength, np.abs(p[g][:, :, :n_actions].mean(0)).max(1))
    rows = np.argsort(-strength)[:n_rows]

    # Showing only the named features makes a model that spreads its attribution look
    # empty, which is a different claim from "nothing influences it". The remaining
    # columns are summed into one row so every panel is a COMPLETE decomposition: the
    # rows sum to (logit - base) for that action, by local accuracy.
    rest = np.array([f for f in range(n_feat) if f not in set(rows.tolist())])

    def matrix(m, sel):
        p = data[m]['phi'][sel][:, :, :n_actions]
        return np.vstack([p[:, rows].mean(0), p[:, rest].sum(1).mean(0)[None]])

    mats = {(m, g): matrix(m, sel)
            for m in models
            for g, sel in (('fires', data[m]['lab']), ('off', ~data[m]['lab']))
            if sel.sum()}

    # Normalise to [-1, 1] on the largest magnitude in this environment, so its four
    # panels stay comparable and no exponent appears on the plot. Each environment gets
    # its own divisor -- the two have different ensembles and different action sets, and a
    # shared divisor would flatten whichever attributes less.
    scale = max(np.abs(v).max() for v in mats.values())
    mats = {k: v / scale for k, v in mats.items()}
    row_names = [polar_name(int(f)) for f in rows] + [f'all {len(rest)} other']
    n_fire = int(data[models[0]]['lab'].sum())
    n_tot = int(len(data[models[0]]['lab']))
    return dict(mats=mats, models=models, rows=row_names, actions=names, scale=scale,
                data=data, n_states=n_tot, n_fire=n_fire)


TITLE = {'corner': 'Corner', 'dynamiccrossing': 'DynamicCrossing',
         'fragilecrossing': 'FragileCrossing'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shap', default='results/interpretability/shap_corner')
    ap.add_argument('--envs', nargs='+', default=['corner', 'fragilecrossing'])
    ap.add_argument('--rows', type=int, default=5)
    ap.add_argument('--models', nargs='+', default=[GUIDED],
                    help='which policies to show. Default is Split-RL alone: the question '
                         'is descriptive -- which features drive which actions, and does '
                         'that change across the guidance partition -- and it does not '
                         'need a second model to be answered.')
    ap.add_argument('--width', type=float, default=7.0)
    ap.add_argument('--out', default='results/interpretability/fig_shap_matrix.png')
    args = ap.parse_args()

    blocks = []
    for env in args.envs:
        b = panels_for(args.shap, env, args.rows, args.models)
        if b is None:
            print(f'  {env}: need both models, skipping')
            continue
        b['env'] = env
        blocks.append(b)
    if not blocks:
        return

    # One row per (environment, model), two columns for the two label groups. The two
    # environments keep separate divisors -- different ensembles and different action
    # sets -- so the numbers are comparable within a block, not across blocks.
    n_rows = sum(len(b['models']) for b in blocks)
    per = len(blocks[0]['rows'])
    fs = 6.8 * args.width / 7.0
    fig_h = 0.20 * per * n_rows + 0.95
    fig, axes = plt.subplots(n_rows, 2, figsize=(args.width, fig_h), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    norm = Normalize(-1, 1)

    r = 0
    for b in blocks:
        # Action sets differ per environment (Corner has 4, FragileCrossing 5), so each
        # block carries its own x labels on its own bottom row. Labelling only the
        # figure's last row would put FragileCrossing's five names under Corner's four
        # columns.
        last_of_block = r + len(b['models']) - 1
        for m in b['models']:
            for c, g in enumerate(('off', 'fires')):
                ax = axes[r][c]
                M = b['mats'][(m, g)]
                ax.imshow(M, cmap=DIV, norm=norm, aspect='auto')
                for i in range(M.shape[0]):
                    for j in range(M.shape[1]):
                        ax.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center',
                                fontsize=fs * 0.80,
                                color=INK if abs(M[i, j]) < 0.55 else 'white')
                ax.set_xticks(range(len(b['actions'])))
                ax.set_yticks(range(len(b['rows'])))
                ax.tick_params(length=0)
                ax.set_xticklabels(b['actions'] if r == last_of_block else [],
                                   fontsize=fs, color=INK)
                ax.set_yticklabels(b['rows'] if c == 0 else [], fontsize=fs, color=INK)
                ax.axhline(len(b['rows']) - 1.5, color=INK2, lw=0.8)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title('guidance does not fire' if g == 'off'
                                 else 'guidance fires', fontsize=fs * 1.15,
                                 color=INK, pad=4)
                if c == 0:
                    ax.text(-0.62, 0.5, f"{TITLE[b['env']]}\n{m}",
                            transform=ax.transAxes, rotation=90, va='center',
                            ha='center', fontsize=fs, color=INK)
                # State counts belong in the audit file, not on the figure.
            r += 1

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIV),
                      ax=list(axes.ravel()), fraction=0.022, pad=0.02)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(['against', '0', 'for'])
    cb.ax.tick_params(labelsize=fs, colors=INK2, length=0)
    cb.outline.set_visible(False)

    for pth in (args.out, os.path.splitext(args.out)[0] + '.pdf'):
        fig.savefig(pth, dpi=200, facecolor=SURFACE, bbox_inches='tight')
        print(f'  wrote {pth}')
    plt.close(fig)

    for b in blocks:
        print(f"  {TITLE[b['env']]}: normalised by {b['scale']:.3e} per tree")
        for m in b['models']:
            a, o = b['mats'][(m, 'fires')], b['mats'][(m, 'off')]
            print(f'    {m:14s} |fires - off| mean {np.abs(a - o).mean():.3f}  '
                  f'max {np.abs(a - o).max():.3f}')


if __name__ == '__main__':
    main()
