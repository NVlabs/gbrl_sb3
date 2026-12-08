"""Draw the SHAP comparison from the precomputed attribution files.

Reads only npz, never the environment or the checkpoints, so the figure can be re-cut
without recomputing anything. Two inputs, because the two questions are not the same one:

  results/interpretability/shap_taken/    DynamicCrossing, FragileCrossing.
      Every unique state the policy visited, attributed to the action it ACTUALLY took.
      The question is "why did this agent do what it did", so there is one attribution
      vector per state and the panels are directly comparable across models.

  results/interpretability/shap_corner/   Corner.
      No trajectory reaches the conflict region -- the guided agent learned to avoid it --
      so there is no taken action to attribute. Instead every standable state near the
      hazard is enumerated at every heading and ALL actions are attributed, which asks the
      counterfactual "how does the action preference here depend on the conflict" rather
      than "what did it do".

Values are per tree (divided by the ensemble size) so the two models compare despite
different tree counts, and they are signed toward the action in question.

Usage:
    python3.10 scripts/exp/shap_figure.py
    python3.10 scripts/exp/shap_figure.py --taken_only
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.exp.shap_compare import (GUIDED, UNGUIDED, INK, INK2, SURFACE, COST_C,
                                      REWARD_C, fig_compare)
from scripts.exp.split_features import core_features, polar_name

# MiniGrid's base actions, plus the per-environment extras. DynamicCrossing adds `wait`
# (SpecialActions, n=4); FragileCrossing adds `drop` at 4. Naming these mattered once --
# index 3 is `wait`, not `pickup`.
ACTIONS = ['turn left', 'turn right', 'forward', 'wait', 'drop']


def load(d, envs=None):
    """Group attribution files by environment -> model."""
    per_env = defaultdict(dict)
    if not os.path.isdir(d):
        return per_env
    for f in sorted(os.listdir(d)):
        if not f.endswith('.npz') or f.endswith('_partial.npz'):
            continue
        if envs and not any(e in f for e in envs):
            continue
        z = np.load(os.path.join(d, f), allow_pickle=True)
        nice = str(z['env_name']).replace('MiniGrid-', '').replace('-v0', '')
        per_env[nice][str(z['model'])] = dict(
            phi=z['phi'], is_cost=z['label'] > 0,
            n_actions=int(z['n_actions']), n_trees=int(z['n_trees']),
            act=z['act'] if 'act' in z.files else None)
    return per_env


def summarise(per_env, kind):
    """Print what is in each panel before drawing it, so a thin group is visible.

    The conflict / safe counts are the ones that decide whether a panel is reportable:
    a beeswarm over ten points shows individual states, not a distribution.
    """
    core = np.array(core_features())
    for env, d in per_env.items():
        print(f'\n  {env}  [{kind}]')
        for mdl, v in d.items():
            phi, ic = v['phi'], v['is_cost']
            # Corner keeps every action, so collapse the action axis by its strongest
            # attribution before ranking features; the taken-action files are already 2-D.
            mag = np.abs(phi) if phi.ndim == 2 else np.abs(phi).max(axis=2)
            top = core[np.argsort(-mag[:, core].mean(axis=0))[:4]]
            print(f'    {mdl:14s} {len(phi):4d} states  '
                  f'{int(ic.sum()):3d} conflict / {int((~ic).sum()):3d} safe  '
                  f'{v["n_trees"]:5d} trees')
            for f in top:
                sep = ''
                if ic.any() and (~ic).any():
                    sep = (f'   conflict {mag[ic, f].mean() * 1e3:7.3f}'
                           f'  safe {mag[~ic, f].mean() * 1e3:7.3f}')
                print(f'        {polar_name(int(f)):22s} '
                      f'|phi| {mag[:, f].mean() * 1e3:7.3f}{sep}')


def fig_corner(per_env, out, actions=(2, 0, 1), per_model=3, min_share=0.10):
    """Corner: one column per action, rows are features, one dot per enumerated state.

    Nothing was 'taken' here, so each column is a counterfactual: had the agent chosen
    this action in this state, which features would have argued for it. Splitting the
    dots by guidance label asks whether the conflict is legible to the model at all --
    if the red and blue clouds sit on top of each other for a feature, that feature is
    read the same way whether or not stepping forward is about to cost.
    """
    envs = list(per_env)
    if not envs:
        print('  no corner data')
        return
    env = envs[0]
    models = [m for m in (GUIDED, UNGUIDED) if m in per_env[env]]
    core = np.array(core_features())

    keep = []
    for m in models:
        phi = per_env[env][m]['phi']
        mag = np.abs(phi[:, core][:, :, list(actions)]).max(axis=2).mean(axis=0)
        order, mag = core[np.argsort(-mag)], np.sort(mag)[::-1]
        n = max(1, int((mag >= min_share * mag[0]).sum()))
        keep += list(order[:min(per_model, n)])
    rows = list(dict.fromkeys(keep))
    strength = {f: max(np.abs(per_env[env][m]['phi'][:, f, list(actions)]).mean()
                       for m in models) for f in rows}
    rows = sorted(rows, key=lambda f: -strength[f])[::-1]

    nr, nc = len(models), len(actions)
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 0.62 * len(rows) * nr + 2.8),
                             squeeze=False, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    scale = 1e3
    vmax = max(np.abs(per_env[env][m]['phi'][:, rows][:, :, list(actions)]).max()
               for m in models) * scale * 1.10
    rng = np.random.default_rng(0)
    handles = None

    for r, mdl in enumerate(models):
        d = per_env[env][mdl]
        phi, ic = d['phi'] * scale, d['is_cost'].astype(bool)
        for c, a in enumerate(actions):
            ax = axes[r][c]
            for row, f in enumerate(rows):
                for msk, col, lab in ((~ic, REWARD_C, 'guidance off (no conflict)'),
                                      (ic, COST_C, 'guidance fires (conflict)')):
                    xs = phi[msk, f, a]
                    ax.scatter(xs, row + rng.uniform(-0.16, 0.16, len(xs)), s=30,
                               color=col, alpha=0.80, linewidths=0, zorder=3,
                               label=lab if (r == 0 and c == 0 and row == 0) else None)
            ax.axvline(0, color=INK2, lw=1.0, zorder=2)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([polar_name(int(f)) for f in rows], fontsize=13, color=INK)
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.tick_params(axis='x', labelsize=12, colors=INK2)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#e6e5e2', lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for sp in ('top', 'right', 'left'):
                ax.spines[sp].set_visible(False)
            ax.spines['bottom'].set_color('#8a8880')
            ax.set_facecolor(SURFACE)
            if r == 0:
                ax.set_title(ACTIONS[a], fontsize=15, color=INK, pad=8, weight='medium')
            if c == 0:
                ax.text(-0.42, 0.5, mdl, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontsize=15, color=INK)
                if r == 0:
                    handles = ax.get_legend_handles_labels()[0]

    fig.suptitle('Corner: what would argue for each action, near the hazard',
                 fontsize=18, color=INK, y=0.985, weight='medium')
    fig.text(0.5, 0.05,
             r'against   $\longleftarrow$   0   $\longrightarrow$   for the action'
             r'        ($\times 10^{-3}$ per tree)',
             ha='center', fontsize=13, color=INK2)
    if handles:
        fig.legend(handles, ['guidance off (no conflict)', 'guidance fires (conflict)'],
                   loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                   fontsize=13, markerscale=1.6, columnspacing=2.4)
    fig.tight_layout(rect=[0.03, 0.09, 0.995, 0.955])
    for p in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(p, dpi=200, facecolor=SURFACE)
        print(f'  wrote {p}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--taken', default='results/interpretability/shap_taken')
    ap.add_argument('--corner', default='results/interpretability/shap_corner')
    ap.add_argument('--out', default='results/interpretability')
    ap.add_argument('--envs', nargs='+', default=None)
    ap.add_argument('--taken_only', action='store_true')
    args = ap.parse_args()

    taken = load(args.taken, args.envs)
    if taken:
        summarise(taken, 'action taken')
        fig_compare(taken, os.path.join(args.out, 'fig_shap_taken.png'))
    else:
        print('  no taken-action data yet')

    if not args.taken_only:
        corner = load(args.corner, args.envs)
        if corner:
            summarise(corner, 'all actions')
            fig_corner(corner, os.path.join(args.out, 'fig_shap_corner.png'))
        else:
            print('  no corner data yet')


if __name__ == '__main__':
    main()
