"""SHAP for the action taken, over the unique states in the recorded rollouts.

The dataset holds every step of every rollout; many steps repeat the same observation and
GBRL is deterministic, so attribution is computed once per distinct (observation, action)
pair. Results are written after every chunk, so an interrupted run resumes instead of
starting over.

Positive SHAP means the feature argued FOR the action taken, negative against it. Values
are divided by the ensemble size so models with different tree counts compare, and local
accuracy (base + sum(phi) == predict_policy) is asserted on every chunk.

Usage:
    python3.10 scripts/exp/shap_taken.py --envs dynamiccrossing
"""
import argparse, os, sys, glob
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner

NAME = {'split_rl': 'Split-RL', 'ppo_lag_gbrl': 'PPO-Lag (GBT)'}


def unique_pairs(obs, act, label):
    key = np.array([o.tobytes() + bytes([int(a)]) for o, a in zip(obs, act)])
    _, idx = np.unique(key, return_index=True)
    idx = np.sort(idx)
    return obs[idx], act[idx], label[idx], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='results/interpretability/shap_dataset_sweep')
    ap.add_argument('--out', default='results/interpretability/shap_taken')
    ap.add_argument('--envs', nargs='+', default=['dynamiccrossing'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--chunk', type=int, default=32)
    args = ap.parse_args()
    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    os.makedirs(args.out, exist_ok=True)

    for f in sorted(os.listdir(args.dataset)):
        if not f.endswith('.npz') or not any(e in f for e in args.envs):
            continue
        d = np.load(os.path.join(args.dataset, f), allow_pickle=True)
        sub = 'ppo_lag_gbrl' if 'ppo_lag_gbrl' in f else 'split_rl'
        obs, act, lab, idx = unique_pairs(d['obs'], d['act'], d['label'])
        n_actions = int(d['n_actions'])
        part = os.path.join(args.out, f.replace('.npz', '_partial.npz'))
        done = 0
        phis = []
        if os.path.exists(part):
            z = np.load(part); phis = [z['phi']]; done = len(z['phi'])
            print(f'  {f}: resuming at {done}/{len(obs)}', flush=True)
        if done >= len(obs):
            print(f'  {f}: complete'); continue
        print(f'  {f}: {len(d["obs"])} steps -> {len(obs)} unique '
              f'({int((lab > 0).sum())} conflict)', flush=True)

        vec_env, wrapped = build_env(str(d['env_name']), 0); wrapped.reset(seed=0)
        m = load_split_rl(str(d['ckpt']), vec_env, args.device,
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
            tol = 1e-3 * max(1.0, float(np.abs(pol).max()))
            if err > tol:
                raise RuntimeError(f'local accuracy violated: {err:.3e} > {tol:.3e}')
            a = np.clip(act[i:i + args.chunk], 0, n_actions - 1)
            phis.append(ph[np.arange(len(X)), :, a] / n_trees)
            np.savez_compressed(part, phi=np.concatenate(phis, axis=0))
            print(f'    {min(i + args.chunk, len(obs))}/{len(obs)}  '
                  f'local-acc {err:.2e}', flush=True)

        phi = np.concatenate(phis, axis=0)
        out = os.path.join(args.out, f)
        np.savez_compressed(out, phi=phi, act=act, label=lab, src_idx=idx,
                            env_name=str(d['env_name']), model=NAME[sub],
                            n_actions=n_actions, n_trees=n_trees)
        os.remove(part)
        print(f'    -> {out}', flush=True)


if __name__ == '__main__':
    main()
