"""What drove the action the policy actually took?

This replaces an earlier framing that fixed the action to "forward" and varied the state.
That asked "if the agent were to step forward, what would drive it?", which attributes a
decision the agent may never have made. Here the attribution is always for the action the
policy actually selected, so every point is a real decision.

Two experiments, because the two settings support different questions.

  ON-POLICY  (FragileCrossing, DynamicCrossing)
      The agent must cross the hazard, so conflict states occur naturally. Roll out over
      several layout seeds, and for every visited state take the SHAP of the action that
      was taken. Split by whether the guidance fired. Answers: while acting, what drives
      the agent's decisions, and does that change when the conflict appears?

  ENUMERATED  (Corner)
      The lava is avoidable and the trained agent achieves zero cost, so it never occupies
      a conflict state and there is no on-policy set. Instead enumerate every state and
      attribute every action, giving the complete feature-by-action structure rather than
      a sample of it. Answers: which features govern which actions?

Both run for Split-RL and for the unguided PPO-Lag (GBT) baseline, which shares the
backbone, data and training budget and differs only in guided splitting.

SHAP notes:
  * Linear TreeSHAP over the whole ensemble, policy logits only (outputs 0..n_actions-1;
    the value and cost-value heads are dropped).
  * Divided by the number of trees. A boosted model's output is a sum over trees, so raw
    SHAP grows with training length and is not comparable across models with different
    tree counts.
  * The per-action SHAPs sum to ~0 across actions, so a value is already relative to the
    other actions and its sign is meaningful.

Usage:
    python3.10 scripts/exp/action_attribution.py
    python3.10 scripts/exp/action_attribution.py --replot
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE, rollout
from scripts.exp.routing_table import enumerate_states
from scripts.exp.split_features import core_features, polar_name

GUIDED, UNGUIDED = 'Split-RL', 'PPO-Lag (GBT)'
SUBDIR = {GUIDED: 'split_rl', UNGUIDED: 'ppo_lag_gbrl'}
ACTIONS = ['turn left', 'turn right', 'forward', 'pickup']
MODE = {'MiniGrid-Corner-v0': 'enumerated',
        'MiniGrid-FragileCrossing-v0': 'on-policy',
        'MiniGrid-DynamicCrossing-v0': 'on-policy'}

COST_C, REWARD_C = '#e34948', '#2a78d6'
INK, INK2, SURFACE, MUTED = '#0b0b0b', '#52514e', '#fcfcfb', '#8a8880'
SEQ = plt.cm.RdBu_r


def ckpt_path(env_name, model_name):
    return (f'saved_models/minigrid/minigrid/{env_name}/{SUBDIR[model_name]}/'
            f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')


def policy_shap(model, obs, n_actions, chunk=64):
    """Signed per-tree SHAP for the policy logits: (states, features, actions)."""
    L = _learner(model)
    n_trees = int(model.policy.model.get_num_trees())
    out = []
    for i in range(0, len(obs), chunk):
        s = np.asarray(L.shap(obs[i:i + chunk]), dtype=np.float64)
        out.append(s[:, :, :n_actions])
        print(f'      shap {min(i + chunk, len(obs))}/{len(obs)}', flush=True)
    return np.concatenate(out, axis=0) / n_trees


def collect_on_policy(model, wrapped, n_seeds, n_episodes=3, max_steps=300):
    """Visited states, the action taken at each, and the guidance label.

    Pooled over layout seeds: one seed gives a short near-deterministic episode with only
    a handful of conflict states, so several layouts are needed to get enough of them.
    Actions are taken deterministically, i.e. exactly what the policy would do.
    """
    obs, lab, act = [], [], []
    for sd in range(n_seeds):
        wrapped.reset(seed=sd)
        model.set_random_seed(sd)
        d = rollout(model, wrapped, n_episodes, max_steps, sd, deterministic=True)
        o = np.asarray(d['obs'])
        a, _ = model.predict(o, deterministic=True)
        obs.append(o)
        lab.append(np.asarray(d['label'], dtype=float))
        act.append(np.asarray(a).reshape(-1))
        wrapped.reset(seed=sd)
    return np.concatenate(obs), np.concatenate(lab), np.concatenate(act)


def taken_action_shap(imp, actions):
    """SHAP for the action actually taken, per state: (states, features)."""
    return imp[np.arange(len(imp)), :, actions.astype(int)]


# --------------------------------------------------------------------- figures
def fig_on_policy(data, out, top_k=6):
    """One dot per visited state: what drove the action the policy chose."""
    envs = [e for e in data if data[e]['mode'] == 'on-policy' and data[e]['models']]
    if not envs:
        print('  no on-policy environments to plot')
        return
    ncol = max(len(data[e]['models']) for e in envs)
    core = np.array(core_features())

    rows = {}
    for e in envs:
        keep = []
        for d in data[e]['models'].values():
            v = np.abs(d['taken'][:, core]).mean(axis=0)
            keep += list(core[np.argsort(-v)][:top_k // 2 + 1])
        uniq = list(dict.fromkeys(keep))
        strength = {f: max(np.abs(d['taken'][:, f]).mean()
                           for d in data[e]['models'].values()) for f in uniq}
        rows[e] = sorted(uniq, key=lambda f: -strength[f])[:top_k][::-1]

    heights = [0.62 * len(rows[e]) for e in envs]
    fig, axes = plt.subplots(len(envs), ncol, figsize=(6.6 * ncol, sum(heights) + 2.7),
                             squeeze=False, sharex=True,
                             gridspec_kw={'height_ratios': heights})
    fig.patch.set_facecolor(SURFACE)
    scale = 1e3
    vmax = max(np.abs(d['taken'][:, rows[e]]).max()
               for e in envs for d in data[e]['models'].values()) * scale * 1.10
    rng = np.random.default_rng(0)
    handles = None

    for r, env in enumerate(envs):
        present = list(data[env]['models'])
        for c in range(ncol):
            ax = axes[r][c]
            if c >= len(present):
                ax.set_visible(False)
                continue
            d = data[env]['models'][present[c]]
            t, iscost = d['taken'] * scale, data[env]['label'] > 0
            for row, f in enumerate(rows[env]):
                for m_, col, lab in ((~iscost, REWARD_C, 'guidance off'),
                                     (iscost, COST_C, 'guidance fires')):
                    xs = t[m_, f]
                    ys = row + rng.uniform(-0.16, 0.16, len(xs))
                    ax.scatter(xs, ys, s=26, color=col, alpha=0.72, linewidths=0,
                               zorder=3,
                               label=lab if (r == 0 and c == 0 and row == 0) else None)
            ax.axvline(0, color=INK2, lw=1.0, zorder=2)
            ax.set_yticks(range(len(rows[env])))
            if c == 0:
                ax.set_yticklabels([polar_name(int(f)) for f in rows[env]],
                                   fontsize=13, color=INK)
            else:
                ax.set_yticklabels([])
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(-0.6, len(rows[env]) - 0.4)
            ax.set_title(f'{env} - {present[c]}', fontsize=15, color=INK, pad=8,
                         weight='medium')
            ax.tick_params(axis='x', labelsize=12, colors=INK2)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#e6e5e2', lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for sp in ['top', 'right', 'left']:
                ax.spines[sp].set_visible(False)
            ax.spines['bottom'].set_color(MUTED)
            ax.set_facecolor(SURFACE)
            if r == 0 and c == 0:
                handles = ax.get_legend_handles_labels()[0]

    fig.suptitle('What drove the action the agent actually took',
                 fontsize=18, color=INK, y=0.985, weight='medium')
    fig.text(0.5, 0.055,
             'argues against the chosen action   <-   0   ->   argues for it'
             r'        ($\times 10^{-3}$ per tree)',
             ha='center', fontsize=13, color=INK2)
    if handles:
        fig.legend(handles, ['guidance off', 'guidance fires'], loc='lower center',
                   bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=13,
                   markerscale=1.6, columnspacing=2.4)
    fig.tight_layout(rect=[0.005, 0.095, 0.995, 0.955])
    for path in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        print(f'  wrote {path}')
    plt.close(fig)


def fig_enumerated(data, out, top_k=8):
    """Feature x action map over every enumerated state: which feature governs what."""
    envs = [e for e in data if data[e]['mode'] == 'enumerated' and data[e]['models']]
    if not envs:
        print('  no enumerated environments to plot')
        return
    core = np.array(core_features())
    for env in envs:
        present = list(data[env]['models'])
        lab = data[env]['label'] > 0
        n_act = data[env]['models'][present[0]]['imp'].shape[2]
        fig, axes = plt.subplots(1, len(present) * 2,
                                 figsize=(4.6 * len(present) * 2, 0.52 * top_k + 3.0),
                                 squeeze=False)
        fig.patch.set_facecolor(SURFACE)
        # rank features by overall influence across all actions, both models
        strength = {f: max(np.abs(d['imp'][:, f, :]).mean()
                           for d in data[env]['models'].values()) for f in core}
        rows = sorted(core, key=lambda f: -strength[f])[:top_k]
        vmax = max(np.abs(d['imp'][:, rows, :].mean(axis=0)).max()
                   for d in data[env]['models'].values()) * 1e3

        col = 0
        for mdl in present:
            d = data[env]['models'][mdl]
            for grp, m_ in (('guidance fires', lab), ('guidance off', ~lab)):
                ax = axes[0][col]; col += 1
                M = d['imp'][m_][:, rows, :].mean(axis=0) * 1e3
                im = ax.imshow(M, cmap=SEQ, vmin=-vmax, vmax=vmax, aspect='auto')
                ax.set_xticks(range(n_act))
                ax.set_xticklabels(ACTIONS[:n_act], fontsize=11, rotation=30, ha='right')
                ax.set_yticks(range(len(rows)))
                ax.set_yticklabels([polar_name(int(f)) for f in rows] if col == 1 else [],
                                   fontsize=12, color=INK)
                ax.set_title(f'{mdl}\n{grp}', fontsize=13, color=INK, pad=8)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02)
        cb.set_label(r'mean SHAP for that action  ($\times 10^{-3}$ per tree)',
                     fontsize=11, color=INK2)
        cb.ax.tick_params(labelsize=10, colors=INK2, length=0)
        cb.outline.set_visible(False)
        fig.suptitle(f'{env}: which features govern which actions '
                     f'(all {len(lab)} states, all actions)',
                     fontsize=16, color=INK, y=0.99, weight='medium')
        p = out.replace('.png', f'_{env.lower()}.png')
        for path in (p, os.path.splitext(p)[0] + '.pdf'):
            fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches='tight')
            print(f'  wrote {path}')
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-FragileCrossing-v0',
                             'MiniGrid-DynamicCrossing-v0'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--traj_seeds', type=int, default=8)
    ap.add_argument('--max_states', type=int, default=120,
                    help='cap states per environment (SHAP is ~10 s/state)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default='results/interpretability/action_cache')
    ap.add_argument('--replot', action='store_true')
    ap.add_argument('--out_onpolicy',
                    default='results/interpretability/fig_action_onpolicy.png')
    ap.add_argument('--out_enum',
                    default='results/interpretability/fig_action_enumerated.png')
    args = ap.parse_args()

    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.cache, exist_ok=True)
    data = {}

    for env_name in args.envs:
        nice = NICE[env_name]
        mode = MODE.get(env_name, 'enumerated')
        print(f'\n=== {nice}  ({mode}) ===')
        avail = {m: ckpt_path(env_name, m) for m in (GUIDED, UNGUIDED)}
        if not os.path.exists(avail[GUIDED]):
            print('  no Split-RL checkpoint; skipping')
            continue
        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        n_actions = int(vec_env.action_space.n)

        cf = os.path.join(args.cache, f'{nice.lower()}_{mode}_{args.max_states}_'
                                      f'{args.seed}.npz')
        if os.path.exists(cf):
            z = np.load(cf, allow_pickle=True)
            obs, label, act = z['obs'], z['label'], z['act']
            print(f'  states cached: {len(label)}')
        elif args.replot:
            print(f'  no cache at {cf}; skipping (--replot)')
            continue
        else:
            ref = load_split_rl(avail[GUIDED], vec_env, args.device)
            if mode == 'on-policy':
                obs, label, act = collect_on_policy(ref, wrapped, args.traj_seeds)
            else:
                obs, label, _, _ = enumerate_states(wrapped, wrapped.unwrapped, env_name)
                wrapped.reset(seed=0)
                act, _ = ref.predict(obs, deterministic=True)
                act = np.asarray(act).reshape(-1)
            if len(label) > args.max_states:
                # Keep the conflict states, which are the scarce ones, and subsample the
                # rest to hold the two groups balanced.
                pos = np.where(label > 0)[0]
                neg = np.where(label == 0)[0]
                k = min(len(pos), args.max_states // 2)
                pos = rng.choice(pos, k, replace=False)
                neg = rng.choice(neg, min(len(neg), args.max_states - k), replace=False)
                sel = np.sort(np.concatenate([pos, neg]))
                obs, label, act = obs[sel], label[sel], act[sel]
            np.savez_compressed(cf, obs=obs, label=label, act=act)
            print(f'  states: {len(label)} ({int((label > 0).sum())} conflict)')

        data[nice] = dict(mode=mode, label=label, act=act, models={})
        for mdl in (GUIDED, UNGUIDED):
            if not os.path.exists(avail[mdl]):
                print(f'  {mdl}: no checkpoint, skipping')
                continue
            sf = os.path.join(args.cache, f'{nice.lower()}_{mode}_{SUBDIR[mdl]}_'
                                          f'{len(label)}_{args.seed}_shap.npz')
            if os.path.exists(sf):
                imp = np.load(sf)['imp']
                print(f'  {mdl}: cached')
            elif args.replot:
                print(f'  {mdl}: no SHAP cache; skipping (--replot)')
                continue
            else:
                print(f'  {mdl}: computing SHAP for {len(obs)} states...')
                m = load_split_rl(avail[mdl], vec_env, args.device,
                                  cls=None if mdl == GUIDED else PPOLagGBRL)
                imp = policy_shap(m, obs, n_actions)
                np.savez_compressed(sf, imp=imp)
            data[nice]['models'][mdl] = dict(imp=imp,
                                             taken=taken_action_shap(imp, act))

    fig_on_policy(data, args.out_onpolicy)
    fig_enumerated(data, args.out_enum)


if __name__ == '__main__':
    main()
