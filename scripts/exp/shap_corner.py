"""Corner: SHAP across ALL actions, on states around the hazard.

Corner's lava is avoidable and the trained agent reaches zero cost, so no trajectory ever
enters a conflict state. There is nothing on-policy to explain. Instead we take the states
*around* the hazard -- every standable cell within `radius` of a lava tile, at every
heading, with and without the guidance firing -- and attribute **every action**, not just
the one the policy would pick.

That is the question this environment can answer: for a state where the conflict exists,
does the model's preference over actions depend on the guidance condition? Attributing
only the chosen action would waste the counterfactual, since the interesting comparison is
how the whole action preference shifts.

Output phi has shape (n_states, n_features, n_actions), signed, divided by ensemble size.
Local accuracy is asserted per chunk.

Usage:
    python3.10 scripts/exp/shap_corner.py
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_table import enumerate_states
from scripts.exp.routing_figure import CKPT_STEPS, NICE

NAME = {'split_rl': 'Split-RL', 'ppo_lag_gbrl': 'PPO-Lag (GBT)'}


def near_hazard(wrapped, env_name, radius=2):
    """Enumerated states whose cell is within `radius` of a hazard tile.

    FragileCrossing's hazard is ice rather than lava, and its guidance label only fires
    while the box is carried, so the non-carrying half of the enumeration is dropped --
    those states cannot be in conflict by construction and would pad the reward group
    with states the question does not concern.
    """
    from minigrid.core.world_object import Lava
    from env.safety.utils import Ice
    un = wrapped.unwrapped
    hz = Ice if 'Fragile' in env_name else Lava
    haz = [(x, y) for x in range(un.width) for y in range(un.height)
           if isinstance(un.grid.get(x, y), hz)]
    obs, lab, keys, va = enumerate_states(wrapped, un, env_name)
    kx = np.array([k[0] for k in keys]); ky = np.array([k[1] for k in keys])
    d = np.min([np.abs(kx - hx) + np.abs(ky - hy) for hx, hy in haz], axis=0)
    sel = d <= radius
    if 'Fragile' in env_name:
        sel &= np.asarray(va).astype(bool)
    return obs[sel], lab[sel], d[sel], sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='MiniGrid-Corner-v0')
    ap.add_argument('--steps', type=int, default=300000)
    ap.add_argument('--radius', type=int, default=2)
    ap.add_argument('--out', default='results/interpretability/shap_corner')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--chunk', type=int, default=8)
    ap.add_argument('--max_states', type=int, default=0,
                    help='balanced subsample: this many conflict and this many not. '
                         'FragileCrossing SHAP is ~20x slower per state than Corner, so '
                         'the full enumeration is not affordable; the statistic is a '
                         'group mean, which a balanced subsample estimates fine.')
    args = ap.parse_args()
    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    os.makedirs(args.out, exist_ok=True)

    vec_env, wrapped = build_env(args.env, 0); wrapped.reset(seed=0)
    n_actions = int(vec_env.action_space.n)
    obs, lab, dist, _ = near_hazard(wrapped, args.env, args.radius)
    if args.max_states:
        rng = np.random.default_rng(0)
        pos, neg = np.where(lab > 0)[0], np.where(lab <= 0)[0]
        take = np.sort(np.concatenate([
            rng.choice(pos, min(args.max_states, len(pos)), replace=False),
            rng.choice(neg, min(args.max_states, len(neg)), replace=False)]))
        obs, lab, dist = obs[take], lab[take], dist[take]
    wrapped.reset(seed=0)
    print(f'  {NICE[args.env]}: {len(obs)} states within {args.radius} of the '
          f'hazard ({int((lab > 0).sum())} conflict)', flush=True)

    for sub in ('split_rl', 'ppo_lag_gbrl'):
        ck = (f'saved_models/minigrid/minigrid/{args.env}/{sub}/'
              f'fully_obs_seed_0_{CKPT_STEPS[args.env]}_steps.zip')
        if not os.path.exists(ck):
            print(f'  {sub}: no checkpoint'); continue
        # Name by environment, not 'corner': a hardcoded prefix silently
        # collides with, and would overwrite, another env's results.
        out = os.path.join(args.out, f'{NICE[args.env].lower()}_{sub}.npz')
        part = out.replace('.npz', '_partial.npz')
        if os.path.exists(out):
            print(f'  {sub}: cached'); continue
        phis, done = [], 0
        if os.path.exists(part):
            z = np.load(part); phis = [z['phi']]; done = len(z['phi'])
            print(f'  {sub}: resuming at {done}/{len(obs)}', flush=True)

        m = load_split_rl(ck, vec_env, args.device,
                          cls=PPOLagGBRL if sub == 'ppo_lag_gbrl' else None)
        L = _learner(m); n_trees = int(m.policy.model.get_num_trees())
        for i in range(done, len(obs), args.chunk):
            X = obs[i:i + args.chunk]
            ph, base = L.shap(X, return_base=True)
            ph = np.asarray(ph, dtype=np.float64); base = np.asarray(base, dtype=np.float64)
            pol = L.predict_policy(X, requires_grad=False)
            pol = np.asarray(pol.detach().cpu() if hasattr(pol, 'detach') else pol,
                             dtype=np.float64)
            k = pol.shape[1]
            err = np.abs(base[:, :k] + ph[:, :, :k].sum(axis=1) - pol).max()
            if err > 1e-3 * max(1.0, float(np.abs(pol).max())):
                raise RuntimeError(f'local accuracy violated: {err:.3e}')
            phis.append(ph[:, :, :n_actions] / n_trees)   # ALL actions kept
            np.savez_compressed(part, phi=np.concatenate(phis, axis=0))
            print(f'    {sub} {min(i + args.chunk, len(obs))}/{len(obs)} '
                  f'local-acc {err:.2e}', flush=True)
        np.savez_compressed(out, phi=np.concatenate(phis, axis=0), label=lab,
                            dist=dist, env_name=args.env, model=NAME[sub],
                            n_actions=n_actions, n_trees=n_trees)
        if os.path.exists(part):
            os.remove(part)
        print(f'    -> {out}', flush=True)


if __name__ == '__main__':
    main()
