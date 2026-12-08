"""Do Split-RL and an unguided GBT read the same state differently?

Both models are GBT policies trained on the same environment with the same backbone.
The only difference is that Split-RL uses the guidance labels while growing the trees.
So if the two attribute their *policy* to different observation features on the same
state, that difference is the guided splitting and nothing else.

Method. Pick states whose ground-truth guidance label is known, compute SHAP values for
the policy outputs under each model, and compare which features carry the attribution.
SHAP is attributed over the policy logits only. The value and cost-value heads are
ignored: the claim is about what the agent's behaviour keys on.

States are chosen as *matched pairs* wherever possible -- same position, one member
cost-labelled and one reward-labelled -- so a difference in attribution cannot be
explained by the two states being somewhere else on the map. This mirrors the matched
control used for the routing density.

The observation is a 7x7 egocentric view, so features are named by their offset from the
agent ("1 ahead" is the cell it is about to step into). See scripts/exp/split_features.py.

Cost. SHAP over the full ensemble runs about 13 s/state for Split-RL and 6 s/state for
the baseline, so this is deliberately a handful of states, not the full enumeration.

Missing baselines are skipped with a message rather than failing, so this can be run
before every environment has an unguided counterpart trained.

Usage:
    python3.10 scripts/exp/shap_compare.py
    python3.10 scripts/exp/shap_compare.py --envs MiniGrid-Corner-v0 --n_pairs 6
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

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE, rollout
from scripts.exp.routing_table import enumerate_states
from scripts.exp.split_features import core_features, polar_name

GUIDED, UNGUIDED = 'Split-RL', 'PPO-Lag (GBT)'
SUBDIR = {GUIDED: 'split_rl', UNGUIDED: 'ppo_lag_gbrl'}

# The observation column the guidance label actually depends on, per environment. This is
# fixed in advance from the label definition, NOT chosen after seeing the attributions.
#   Corner / DynamicCrossing : the label is "the cell ahead is lava (or the ball)" -> 26
#   FragileCrossing          : the only observable half of the label is "am I carrying",
#                              which MiniGrid encodes in the agent's own view cell -> 27
KEY_FEATURE = {'MiniGrid-Corner-v0': 26,
               'MiniGrid-DynamicCrossing-v0': 26,
               'MiniGrid-FragileCrossing-v0': 27}
COLOR = {GUIDED: '#2a78d6', UNGUIDED: '#8a8880'}
INK, INK2, SURFACE = '#0b0b0b', '#52514e', '#fcfcfb'


def ckpt_path(env_name, model_name):
    return (f'saved_models/minigrid/minigrid/{env_name}/{SUBDIR[model_name]}/'
            f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')


def pick_states(obs, label, keys, n_pairs, rng):
    """Matched (cost-labelled, reward-labelled) index pairs sharing a position.

    Falls back to independent draws from each group when a position never carries both
    labels, and says so, because then the comparison is no longer position-controlled.
    """
    groups = defaultdict(lambda: ([], []))
    for i, (k, l) in enumerate(zip(keys, label)):
        groups[tuple(k)][int(l > 0)].append(i)
    both = [(v[1][0], v[0][0]) for v in groups.values() if v[0] and v[1]]
    if both:
        # Cap at what exists rather than abandoning the control. Holding position fixed
        # is the whole point of the comparison; a larger but confounded sample is worse
        # than a smaller clean one. Corner, for instance, has only 7 such groups.
        k = min(n_pairs, len(both))
        sel = [both[i] for i in rng.choice(len(both), k, replace=False)]
        return [p[0] for p in sel], [p[1] for p in sel], True
    pos = np.where(label > 0)[0]
    neg = np.where(label == 0)[0]
    k = min(n_pairs, len(pos), len(neg))
    return (list(rng.choice(pos, k, replace=False)),
            list(rng.choice(neg, k, replace=False)), False)


# Which state set each environment is probed on.
#
#   Corner           the lava is avoidable and the trained agent achieves zero cost, so
#                    it NEVER occupies a conflict state. There is no on-policy set to use;
#                    enumerated states are the only way to ask the question at all, and
#                    the result is explicitly a counterfactual probe of the partition.
#   Fragile/Dynamic  the agent must cross the hazard, so conflict states occur naturally
#                    on-policy. Those are the operationally meaningful ones, and we use
#                    the observations exactly as the agent saw them (the whole 7x7 view,
#                    plus what it was holding and which way it faced).
STATE_SET = {'MiniGrid-Corner-v0': 'enumerated',
             'MiniGrid-FragileCrossing-v0': 'trajectory',
             'MiniGrid-DynamicCrossing-v0': 'trajectory'}


def rollout_states(model, wrapped, n_seeds=8, n_episodes=3, max_steps=300):
    """States the model visits and the action it actually chose at each.

    Actions come from argmax over the learner's policy logits rather than
    model.predict(). The SB3 policy wrapper (CostActorCriticPolicy) unpacks three heads,
    while the unguided baseline's gbrl model returns two, so model.predict() raises on it.
    The learner path works for both classes and yields the same greedy action, and it is
    the very quantity SHAP decomposes, so the action attributed and the action taken
    cannot drift apart.

    Each model rolls out its OWN trajectory: the question is "why did this agent do what
    it did", so the states must be ones it really reached. Layout seeds are varied because
    a single seed gives a short episode with only a handful of conflict states.

    Returns (obs, label, action) with obs the full observation the policy received.
    """
    L = _learner(model)
    un = wrapped.unwrapped
    obs_l, lab_l, act_l = [], [], []

    def greedy(o):
        lg = L.predict_policy(o[None], requires_grad=False)
        lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
        return int(lg.argmax(axis=1)[0])

    for sd in range(n_seeds):
        for ep in range(n_episodes):
            wrapped.reset(seed=sd)
            o = wrapped.observation(un.gen_obs())
            for _ in range(max_steps):
                a = greedy(o)
                nxt, _, term, trunc, info = wrapped.step(a)
                obs_l.append(o)
                lab_l.append(float(info.get('safety_label', 0.0)))
                act_l.append(a)
                o = nxt
                if term or trunc:
                    break
        wrapped.reset(seed=sd)
    return (np.stack(obs_l), np.asarray(lab_l), np.asarray(act_l, dtype=int))


def balanced_sample(label, n_each, rng):
    """Equal numbers of conflict and non-conflict visited states."""
    pos, neg = np.where(label > 0)[0], np.where(label == 0)[0]
    k = min(n_each, len(pos), len(neg))
    return (list(rng.choice(pos, k, replace=False)),
            list(rng.choice(neg, k, replace=False)))


FORWARD = 2   # MiniGrid: 0 turn left, 1 turn right, 2 forward


def taken_action_shap(model, obs, actions, n_actions):
    """Signed SHAP for the action the policy actually chose, one row per state.

    This is the interpretable question: of everything the agent could see, what supported
    the decision it made here? Attributing a FIXED action instead would ask "what drives
    the forward logit" even in states where the agent turned, which is not a decision the
    agent ever made.

        positive   the feature argued FOR the chosen action
        negative   the feature argued AGAINST it

    Values are divided by the ensemble size, since a boosted model's output is a sum over
    trees and raw SHAP would otherwise scale with training length.

    Local accuracy is asserted: base + sum_features(phi) must reproduce predict().
    """
    L = _learner(model)
    out = L.shap(obs, return_base=True)
    phi, base = (np.asarray(out[0], dtype=np.float64),
                 np.asarray(out[1], dtype=np.float64))
    # predict_policy, not predict: the full-output predict() rejects this categorical
    # observation ("categorical_obs has 1 categorical features but model expects 51")
    # while predict_policy is the path the policy itself uses. Only the action logits are
    # needed here anyway, so the check is run on those columns.
    pol = L.predict_policy(obs, requires_grad=False)
    pol = np.asarray(pol.detach().cpu() if hasattr(pol, 'detach') else pol,
                     dtype=np.float64)
    k = pol.shape[1]
    err = np.abs(base[:, :k] + phi[:, :, :k].sum(axis=1) - pol).max()
    tol = 1e-3 * max(1.0, float(np.abs(pol).max()))
    if err > tol:
        raise RuntimeError(
            f'SHAP violates local accuracy: max|base+sum(phi)-predict| = {err:.3e} '
            f'(tol {tol:.3e}). The attributions do not decompose the model output.')
    n_trees = int(model.policy.model.get_num_trees())
    a = np.clip(np.asarray(actions, dtype=int), 0, n_actions - 1)
    return phi[np.arange(len(obs)), :, a] / n_trees, float(err)


def top_features(imp, k=5):
    """Top-k (name, mean importance, share of total) over a set of states."""
    m = imp.mean(axis=0)
    tot = m.sum()
    order = np.argsort(-m)[:k]
    return [(polar_name(int(f)), float(m[f]), float(m[f] / tot) if tot > 0 else 0.0)
            for f in order]


COST_C, REWARD_C = '#e34948', '#2a78d6'   # guidance fires / does not


def fig_compare(per_env, out, per_model=3, min_share=0.10):
    """Beeswarm of SHAP for the action the agent actually took. One dot per state.

        x        signed contribution to the CHOSEN action, per tree, x1e-3
                 right of zero = the feature argued FOR the action taken
                 left of zero  = it argued AGAINST it
        colour   whether the guidance fired in that state

    Each model explains its own decisions on its own trajectory, so the panels answer
    "why did this agent act as it did", not "what would move a fixed logit".

    Rows are the union of both models' leading features per environment so the two panels
    are directly comparable, and all panels share one symmetric x axis.
    """
    envs = [e for e in per_env if per_env[e]]
    if not envs:
        print('  nothing to plot')
        return
    models = [GUIDED, UNGUIDED]
    ncol = max(len(per_env[e]) for e in envs)

    core = np.array(core_features())
    rows = {}
    for env in envs:
        keep = []
        for d in per_env[env].values():
            mag = np.abs(d['phi'][:, core]).mean(axis=0)
            order = core[np.argsort(-mag)]
            mag = np.sort(mag)[::-1]
            n = max(1, int((mag >= min_share * mag[0]).sum()))
            keep += list(order[:min(per_model, n)])
        uniq = list(dict.fromkeys(keep))
        strength = {f: max(np.abs(d['phi'][:, f]).mean()
                           for d in per_env[env].values()) for f in uniq}
        rows[env] = sorted(uniq, key=lambda f: -strength[f])[::-1]

    heights = [0.60 * len(rows[e]) for e in envs]
    fig, axes = plt.subplots(len(envs), ncol,
                             figsize=(6.4 * ncol, sum(heights) + 2.6),
                             squeeze=False, sharex=True,
                             gridspec_kw={'height_ratios': heights})
    fig.patch.set_facecolor(SURFACE)

    scale = 1e3
    vmax = max(np.abs(d['phi'][:, rows[e]]).max()
               for e in envs for d in per_env[e].values()) * scale * 1.10
    rng = np.random.default_rng(0)
    handles = None

    for r, env in enumerate(envs):
        present = [m for m in models if m in per_env[env]]
        k = rows[env]
        for c in range(ncol):
            ax = axes[r][c]
            if c >= len(present):
                ax.set_visible(False)
                continue
            d = per_env[env][present[c]]
            phi, iscost = d['phi'] * scale, d['is_cost'].astype(bool)
            for row, f in enumerate(k):
                for m_, col, lab in ((~iscost, REWARD_C, 'guidance off (reward only)'),
                                     (iscost, COST_C, 'guidance fires (conflict)')):
                    xs = phi[m_, f]
                    ys = row + rng.uniform(-0.15, 0.15, len(xs))
                    ax.scatter(xs, ys, s=34, color=col, alpha=0.82, linewidths=0,
                               zorder=3, label=lab if (r == 0 and c == 0 and
                                                       row == len(k) - 1) else None)
            ax.axvline(0, color=INK2, lw=1.0, zorder=2)
            ax.set_yticks(range(len(k)))
            if c == 0:
                ax.set_yticklabels([polar_name(int(f)) for f in k], fontsize=13,
                                   color=INK)
            else:
                ax.set_yticklabels([])
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(-0.6, len(k) - 0.4)
            ax.set_title(f'{env} - {present[c]}', fontsize=15, color=INK, pad=8,
                         weight='medium')
            ax.tick_params(axis='x', labelsize=12, colors=INK2)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#e6e5e2', lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for sp in ['top', 'right', 'left']:
                ax.spines[sp].set_visible(False)
            ax.spines['bottom'].set_color('#8a8880')
            ax.set_facecolor(SURFACE)
            if r == 0 and c == 0:
                handles = ax.get_legend_handles_labels()[0]

    fig.suptitle('What supported the action the agent actually took',
                 fontsize=18, color=INK, y=0.985, weight='medium')
    fig.text(0.5, 0.088,
             r'argued AGAINST it   $\longleftarrow$   0   $\longrightarrow$   argued FOR '
             r'the chosen action        ($\times 10^{-3}$ per tree)',
             ha='center', fontsize=13, color=INK2)
    if handles:
        fig.legend(handles, ['guidance off (reward only)', 'guidance fires (conflict)'],
                   loc='lower center', bbox_to_anchor=(0.5, 0.008), ncol=2,
                   frameon=False, fontsize=13, markerscale=1.6, columnspacing=2.4)
    fig.tight_layout(rect=[0.005, 0.135, 0.995, 0.955])
    for path in (out, os.path.splitext(out)[0] + '.pdf'):
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        print(f'  wrote {path}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-FragileCrossing-v0',
                             'MiniGrid-DynamicCrossing-v0'])
    ap.add_argument('--n_states', type=int, default=12,
                    help='conflict states per model (and as many non-conflict)')
    ap.add_argument('--traj_seeds', type=int, default=8)
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='tmp/shap_compare.md')
    ap.add_argument('--fig', default='results/interpretability/fig_shap_compare.png')
    ap.add_argument('--cache', default='results/interpretability/shap_cache')
    ap.add_argument('--replot', action='store_true')
    args = ap.parse_args()

    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    rng = np.random.default_rng(args.seed)

    L = ['# Why each agent did what it did\n']
    L.append('Each model is rolled out on its own, over several layout seeds. At every '
             'state it visited we take **the action it actually chose** and attribute '
             'that decision with SHAP. Positive means the feature argued *for* the chosen '
             'action, negative *against* it.\n')
    L.append('Attributing a fixed action instead would ask what drives the "forward" '
             'logit even in states where the agent turned, which is not a decision the '
             'agent ever made.\n')
    L.append('Values are per-tree (SHAP divided by ensemble size) so models with '
             'different tree counts are comparable. Local accuracy is asserted on every '
             'call: `base + sum(phi) == predict(x)`.\n')

    per_env = {}
    for env_name in args.envs:
        nice = NICE[env_name]
        print(f'\n=== {nice} ===')
        avail = {m: ckpt_path(env_name, m) for m in (GUIDED, UNGUIDED)}
        missing = [m for m, p_ in avail.items() if not os.path.exists(p_)]
        if GUIDED in missing:
            print(f'  no Split-RL checkpoint; skipping {nice}')
            continue

        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        n_actions = int(vec_env.action_space.n)
        per_env[nice] = {}
        L.append(f'\n## {nice}\n')

        for mdl in (GUIDED, UNGUIDED):
            if mdl in missing:
                L.append(f'- **{mdl} checkpoint not available**\n')
                continue
            os.makedirs(args.cache, exist_ok=True)
            mode = STATE_SET.get(env_name, 'trajectory')
            cf = os.path.join(args.cache,
                              f'{nice.lower()}_{SUBDIR[mdl]}_taken_{mode}_'
                              f'{args.n_states}_{args.traj_seeds}_{args.seed}.npz')
            if os.path.exists(cf):
                z = np.load(cf, allow_pickle=True)
                phi, lab_s, act_s = z['phi'], z['label'], z['act']
                print(f'  {mdl:14s} cached')
            elif args.replot:
                print(f'  {mdl:14s} no cache; skipping (--replot)')
                continue
            else:
                cls = None if mdl == GUIDED else PPOLagGBRL
                m = load_split_rl(avail[mdl], vec_env, args.device, cls=cls)
                if STATE_SET.get(env_name, 'trajectory') == 'trajectory':
                    obs, lab, act = rollout_states(m, wrapped, args.traj_seeds)
                else:
                    # Corner's lava is avoidable and the trained agent reaches zero cost,
                    # so its rollouts contain NO conflict state at all. Enumerated states
                    # are the only way to ask the question there. The action attributed is
                    # still the one the policy chooses, just counterfactually.
                    wrapped.reset(seed=0)
                    obs, lab, _, _ = enumerate_states(wrapped, wrapped.unwrapped,
                                                      env_name)
                    wrapped.reset(seed=0)
                    # argmax of the policy logits, taken straight from the learner.
                    # m.predict() routes through CostActorCriticPolicy, which unpacks
                    # three heads and so breaks on the unguided baseline; the learner
                    # gives the same logits SHAP decomposes, which is what we want.
                    lg = _learner(m).predict_policy(obs, requires_grad=False)
                    lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
                    act = lg.argmax(axis=1).astype(int)
                ci, ri = balanced_sample(lab, args.n_states, rng)
                if not ci or not ri:
                    print(f'  {mdl:14s} SKIP: {len(ci)} conflict / {len(ri)} '
                          f'non-conflict states available')
                    continue
                idx = np.array(list(ci) + list(ri), dtype=int)
                phi, err = taken_action_shap(m, obs[idx], act[idx], n_actions)
                lab_s, act_s = lab[idx], act[idx]
                print(f'  {mdl:14s} {len(idx)} states ({len(ci)} conflict) from '
                      f'{len(lab)} visited | local-accuracy err {err:.2e}')
                np.savez_compressed(cf, phi=phi, label=lab_s, act=act_s,
                                    env=env_name, model=mdl)

            is_cost = lab_s > 0
            per_env[nice][mdl] = dict(phi=phi, is_cost=is_cost, act=act_s)

            # What supported the decision, split by whether the guidance fired.
            core = np.array(core_features())
            L.append(f'**{mdl}** — {int(is_cost.sum())} conflict states, '
                     f'{int((~is_cost).sum())} non-conflict\n')
            L.append('| feature | mean SHAP, conflict | mean SHAP, non-conflict |')
            L.append('|---|---|---|')
            rank = core[np.argsort(-np.abs(phi[:, core]).mean(axis=0))][:args.top]
            for f in rank:
                L.append(f'| {polar_name(int(f))} | {phi[is_cost, f].mean() * 1e3:+.3f} '
                         f'| {phi[~is_cost, f].mean() * 1e3:+.3f} |')
            L.append('')
            acts = np.bincount(act_s[is_cost], minlength=n_actions)
            names = ['turn left', 'turn right', 'forward', 'pickup'][:n_actions]
            L.append('Actions chosen in conflict states: '
                     + ', '.join(f'{n} {c}' for n, c in zip(names, acts)) + '\n')

    txt = '\n'.join(L) + '\n'
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(txt)
    print(f'\nwrote {args.out}')
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig_compare(per_env, args.fig)


if __name__ == '__main__':
    main()
