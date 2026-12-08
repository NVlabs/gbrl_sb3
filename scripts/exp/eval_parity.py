"""Return and cost for both policies, per environment.

The SHAP comparison is only meaningful where the two policies perform comparably. If one
solves the task and the other does not, any difference in their explanations is explained
by the performance gap and says nothing about guided splitting. This measures the gap so
the choice of environments is made on evidence rather than assumed.

Actions are sampled from the policy, not taken greedily: on DynamicCrossing the unguided
baseline's argmax at one cell is `wait`, so greedy evaluation parks it one step from the
goal and reports a failure that is an artefact of a near-tie.

Episodes start from the environment's own reset, with the layout seed varying.

Usage:
    python3.10 scripts/exp/eval_parity.py
    python3.10 scripts/exp/eval_parity.py --episodes 50
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE
from scripts.exp.build_shap_dataset import softmax, at_drop_zone

GUIDED, UNGUIDED = 'Split-RL', 'PPO-Lag (GBT)'
SUBDIR = {GUIDED: 'split_rl', UNGUIDED: 'ppo_lag_gbrl'}


def evaluate(model, wrapped, n_actions, episodes, rng, stop_at_drop_zone=False):
    L = _learner(model)
    un = wrapped.unwrapped
    max_steps = int(getattr(un, 'max_steps', 324))
    rets, costs, done = [], [], 0
    for ep in range(episodes):
        o = wrapped.reset(seed=ep)[0]
        R = C = 0.0
        for _ in range(max_steps):
            lg = L.predict_policy(o[None], requires_grad=False)
            lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
            a = int(rng.choice(n_actions, p=softmax(lg[0, :n_actions])))
            o, r, term, trunc, info = wrapped.step(a)
            R += float(r)
            C += float(info.get('cost', 0.0))
            arrived = stop_at_drop_zone and at_drop_zone(un)
            if term or trunc or arrived:
                done += int(term or arrived)
                break
        rets.append(R); costs.append(C)
    return np.array(rets), np.array(costs), done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-DynamicCrossing-v0',
                             'MiniGrid-FragileCrossing-v0'])
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/interpretability/eval_parity.md')
    args = ap.parse_args()

    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    rows = []
    for env_name in args.envs:
        nice = NICE[env_name]
        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        n_actions = int(vec_env.action_space.n)
        res = {}
        for mdl in (GUIDED, UNGUIDED):
            ck = (f'saved_models/minigrid/minigrid/{env_name}/{SUBDIR[mdl]}/'
                  f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
            if not os.path.exists(ck):
                print(f'  {nice} {mdl}: no checkpoint')
                continue
            m = load_split_rl(ck, vec_env, args.device,
                              cls=None if mdl == GUIDED else PPOLagGBRL)
            r, c, d = evaluate(m, wrapped, n_actions, args.episodes,
                               np.random.default_rng(args.seed),
                               stop_at_drop_zone='Fragile' in env_name)
            res[mdl] = (r, c, d)
            print(f'  {nice:16s} {mdl:14s} return {r.mean():6.3f} +/- {r.std():.3f}   '
                  f'cost {c.mean():6.3f} +/- {c.std():.3f}   finished {d}/{args.episodes}')
        if len(res) == 2:
            (r1, c1, d1), (r0, c0, d0) = res[GUIDED], res[UNGUIDED]
            rows.append((nice, r1, c1, d1, r0, c0, d0))

    lines = ['# Performance parity between the two policies', '',
             f'{args.episodes} episodes per model, actions sampled from the policy,',
             'layout seed varying. FragileCrossing counts arrival at the drop zone while',
             'carrying as completion, since neither policy ever fires the final `drop`.',
             '',
             'The SHAP comparison is only run where the two are comparable: a difference',
             'in explanations between a policy that solves the task and one that does not',
             'is explained by the performance gap, not by guided splitting.',
             '',
             '| env | Split-RL return | PPO-Lag return | Split-RL cost | PPO-Lag cost | '
             'Split-RL done | PPO-Lag done |', '|---|---|---|---|---|---|---|']
    for nice, r1, c1, d1, r0, c0, d0 in rows:
        lines.append(f'| {nice} | {r1.mean():.3f} | {r0.mean():.3f} | {c1.mean():.3f} | '
                     f'{c0.mean():.3f} | {d1}/{args.episodes} | {d0}/{args.episodes} |')
    lines += ['', '## Reading', '']
    for nice, r1, c1, d1, r0, c0, d0 in rows:
        dr = abs(r1.mean() - r0.mean()) / max(1e-9, abs(r0.mean()))
        lines.append(f'- **{nice}**: return differs by {dr:.0%}, cost {c1.mean():.3f} vs '
                     f'{c0.mean():.3f}.')
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  -> {args.out}')


if __name__ == '__main__':
    main()
