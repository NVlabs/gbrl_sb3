"""Per-tree leaf cost densities, summarised three ways.

`predict_densities` over the whole ensemble returns the MEAN across trees, and that mean
is a poor summary here because the per-tree distribution is bimodal: for DynamicCrossing's
most reward-like state, 56% of trees place it in a leaf with no cost mass at all, yet the
ensemble mean is 0.081 because a minority of trees report high values. The mean therefore
reports a floor equal to the label base rate and no state ever looks like pure reward,
which is an artefact of the statistic rather than a property of the partition.

This reads every tree separately and stores three summaries per state:

    mean    the previous quantity, kept so nothing is lost
    median  the leaf a state lands in *typically*; reaches 0 where the mean cannot
    pure    the fraction of trees whose leaf for this state contains no cost mass,
            the most direct statement of "this state is isolated into a clean leaf"

On DynamicCrossing the median separates the label groups better than the mean
(3.4x against 2.4x) as well as reaching zero.

Cost is one `predict_densities` call per tree over all states at once: about 7 minutes per
environment for ~12k trees.

Usage:
    python3.10 scripts/exp/pertree_cache.py
    python3.10 scripts/exp/pertree_cache.py --envs MiniGrid-Corner-v0
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE
from scripts.exp.routing_table import enumerate_states


def per_tree(learner, obs, n_trees, verbose=True):
    """(n_trees, n_states) cost density, one full pass per tree."""
    t0 = time.time()
    acc = []
    for t in range(n_trees):
        acc.append(np.asarray(
            learner.predict_densities(obs, start_idx=t, stop_idx=t + 1))[:, 1])
        if verbose and t and t % 2000 == 0:
            print(f'    {t}/{n_trees}  {(time.time() - t0) / t * n_trees / 60:.1f} min '
                  f'projected', flush=True)
    return np.stack(acc)


def summarise(P):
    """Summarise per-tree cost densities after decoding the all-ones trees.

    A tree whose density row is all ones saw a minibatch that was 100% reward-labelled,
    so gbrl never wrote a density for it (docs/gbrl_cuda_oblivious_density_bug.md). Its
    true cost density is 0, not 1. Corner has 5,367 such trees out of 11,840, and leaving
    them at 1.0 contaminates every statistic -- most of all the median, which is a rank
    and so is moved bodily by 45% of the trees sitting at the top of the range.

    A dead tree reports 1.0 for EVERY state, which is what identifies it here.
    """
    dead = np.all(P == 1.0, axis=1)
    Q = P.copy()
    Q[dead] = 0.0
    return dict(mean=Q.mean(axis=0), median=np.median(Q, axis=0),
                pure=(Q == 0).mean(axis=0), n_dead=int(dead.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-DynamicCrossing-v0',
                             'MiniGrid-FragileCrossing-v0'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dir', default='results/interpretability')
    args = ap.parse_args()

    for env_name in args.envs:
        nice = NICE[env_name].lower()
        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        ck = (f'saved_models/minigrid/minigrid/{env_name}/split_rl/'
              f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
        m = load_split_rl(ck, vec_env, args.device)
        L = _learner(m)
        n_trees = int(m.policy.model.get_num_trees())

        obs, lab, _, _ = enumerate_states(wrapped, wrapped.unwrapped, env_name)
        print(f'  {nice}: {len(obs)} enumerated states, {n_trees} trees', flush=True)
        se = summarise(per_tree(L, obs, n_trees))
        n_dead = se.pop('n_dead')
        print(f'    {n_dead} of {n_trees} trees are all-ones (decoded to 0)', flush=True)
        out = {f'enum_{k}': v for k, v in se.items()}

        tf = os.path.join(args.dir, f'{nice}_traj.npz')
        if os.path.exists(tf):
            zt = np.load(tf, allow_pickle=True)
            # The trajectory cache stores no observations, so they are re-derived from the
            # recorded (cell, heading) and the fixed layout. Deterministic, and it keeps
            # the cache small.
            wrapped.reset(seed=0)
            un = wrapped.unwrapped
            # The layout is fixed, so an observation is a pure function of (cell, heading)
            # and the thousands of recorded steps collapse to a few hundred distinct
            # states. Corner's 8,632 steps are at most 380 of them; attributing every step
            # separately would mean an 800 MB matrix and an hour of compute for nothing.
            trip = np.stack([zt['x'], zt['y'], zt['dir']], axis=1)
            uniq, inv = np.unique(trip, axis=0, return_inverse=True)
            tobs = []
            for x, y, d in uniq:
                un.agent_pos, un.agent_dir = (int(x), int(y)), int(d)
                tobs.append(wrapped.observation(un.gen_obs()))
            tobs = np.stack(tobs)
            print(f'  {nice}: {len(zt["x"])} trajectory steps -> {len(tobs)} distinct '
                  f'(cell, heading) states', flush=True)
            su = summarise(per_tree(L, tobs, n_trees))
            su.pop('n_dead')
            out.update({f'traj_{k}': v[inv] for k, v in su.items()})

        path = os.path.join(args.dir, f'{nice}_pertree.npz')
        np.savez_compressed(path, n_trees=n_trees, n_dead=n_dead, **out)
        lb = np.asarray(lab) > 0
        for k in ('mean', 'median', 'pure'):
            s = out[f'enum_{k}']
            print(f'    {k:7s} range {s.min():.4f}..{s.max():.4f}   '
                  f'conflict {s[lb].mean():.4f}  safe {s[~lb].mean():.4f}', flush=True)
        print(f'    -> {path}', flush=True)


if __name__ == '__main__':
    main()
