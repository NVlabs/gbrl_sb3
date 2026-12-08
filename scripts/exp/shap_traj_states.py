"""All-action SHAP on the states both policies actually visit.

Corner can enumerate its state space, so both models are attributed on an identical grid.
FragileCrossing cannot -- its label needs the box carried onto the ice, which enumeration
does not reach -- so the comparable state set has to come from the trajectories.

The set is the UNION of the unique observations visited by the two policies, and both
models are then attributed on that same set. Using each model's own states would confound
"the models weigh features differently" with "the models visit different places".

Every action is attributed, not just the one taken, because the question is how the whole
action preference depends on the guidance condition. Output phi has shape
(n_states, n_features, n_actions), matching scripts/exp/shap_corner.py, so the same figure
code reads both.

An earlier FragileCrossing set was built from randomised start positions, which breaks the
pickup-carry-deliver sequence: only 338 of 560 episodes completed and 1.0% of steps were
cost-labelled, leaving nine conflict states. Starting from the environment's own reset and
varying the layout seed gives 58/60 completions and 5.3%.

Usage:
    python3.10 scripts/exp/shap_traj_states.py --env MiniGrid-FragileCrossing-v0
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE
from scripts.exp.build_shap_dataset import softmax, at_drop_zone

NAME = {'split_rl': 'Split-RL', 'ppo_lag_gbrl': 'PPO-Lag (GBT)'}


def visit(model, wrapped, n_actions, seeds, rng, stop_at_drop_zone):
    L = _learner(model)
    un = wrapped.unwrapped
    max_steps = int(getattr(un, 'max_steps', 324))
    O, Lb = [], []
    for sd in range(seeds):
        o = wrapped.reset(seed=int(sd))[0]
        for _ in range(max_steps):
            lg = L.predict_policy(o[None], requires_grad=False)
            lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
            a = int(rng.choice(n_actions, p=softmax(lg[0, :n_actions])))
            O.append(o)
            o, r, term, trunc, info = wrapped.step(a)
            Lb.append(float(info.get('safety_label', 0.0)))
            if term or trunc or (stop_at_drop_zone and at_drop_zone(un)):
                break
    return np.stack(O), np.asarray(Lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='MiniGrid-FragileCrossing-v0')
    ap.add_argument('--seeds', type=int, default=60)
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='results/interpretability/shap_corner')
    args = ap.parse_args()
    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    os.makedirs(args.out, exist_ok=True)

    nice = NICE[args.env]
    vec_env, wrapped = build_env(args.env, 0)
    wrapped.reset(seed=0)
    n_actions = int(vec_env.action_space.n)
    stop = 'Fragile' in args.env

    models = {}
    obs_all, lab_all = [], []
    for sub in ('split_rl', 'ppo_lag_gbrl'):
        ck = (f'saved_models/minigrid/minigrid/{args.env}/{sub}/'
              f'fully_obs_seed_0_{CKPT_STEPS[args.env]}_steps.zip')
        m = load_split_rl(ck, vec_env, args.device,
                          cls=PPOLagGBRL if sub == 'ppo_lag_gbrl' else None)
        models[sub] = (m, ck)
        o, l = visit(m, wrapped, n_actions, args.seeds,
                     np.random.default_rng(0), stop)
        obs_all.append(o); lab_all.append(l)
        print(f'  {sub}: {len(o)} steps, {int((l > 0).sum())} cost-labelled', flush=True)

    obs = np.concatenate(obs_all); lab = np.concatenate(lab_all)
    keys = np.array([o.tobytes() for o in obs])
    _, idx = np.unique(keys, return_index=True)
    idx = np.sort(idx)
    obs, lab = obs[idx], lab[idx]
    print(f'  shared set: {len(obs)} unique states, {int((lab > 0).sum())} conflict',
          flush=True)

    for sub, (m, ck) in models.items():
        L = _learner(m)
        n_trees = int(m.policy.model.get_num_trees())
        part = os.path.join(args.out, f'{nice.lower()}_{sub}_partial.npz')
        phis, done = [], 0
        if os.path.exists(part):
            z = np.load(part); phis = [z['phi']]; done = len(z['phi'])
        for i in range(done, len(obs), args.chunk):
            X = obs[i:i + args.chunk]
            ph, base = L.shap(X, return_base=True)
            ph = np.asarray(ph, dtype=np.float64)
            base = np.asarray(base, dtype=np.float64)
            pol = L.predict_policy(X, requires_grad=False)
            pol = np.asarray(pol.detach().cpu() if hasattr(pol, 'detach') else pol,
                             dtype=np.float64)
            k = pol.shape[1]
            err = np.abs(base[:, :k] + ph[:, :, :k].sum(axis=1) - pol).max()
            if err > 1e-3 * max(1.0, float(np.abs(pol).max())):
                raise RuntimeError(f'local accuracy violated: {err:.3e}')
            phis.append(ph[:, :, :n_actions] / n_trees)
            np.savez_compressed(part, phi=np.concatenate(phis, axis=0))
            print(f'    {sub} {min(i + args.chunk, len(obs))}/{len(obs)} '
                  f'local-acc {err:.2e}', flush=True)
        out = os.path.join(args.out, f'{nice.lower()}_{sub}.npz')
        np.savez_compressed(out, phi=np.concatenate(phis, axis=0), label=lab,
                            env_name=args.env, model=NAME[sub], ckpt=ck,
                            n_actions=n_actions, n_trees=n_trees)
        if os.path.exists(part):
            os.remove(part)
        print(f'    -> {out}', flush=True)


if __name__ == '__main__':
    main()
