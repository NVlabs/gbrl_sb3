"""Enumerate + score every state once, and cache it for the figure scripts.

Scoring every enumerated state against the full ensemble takes a couple of minutes per
environment, far too slow to sit inside a plotting loop. This does it once and writes an
npz holding the per-state records plus everything the figures need to draw the grid, so
figures can be re-cut instantly.

Both decodings of the all-ones density rows are cached side by side (see
``corner_density_maps.ensemble_density_scan``). ``score`` aliases the **zerofill**
estimator, which is primary: an all-ones tree is one whose minibatch was entirely
reward-labelled, so it is real evidence that the region is pure reward, not missing
data. Masking such trees would discard exactly the leaves that cover true-reward states.
``score_masked`` is cached too so the choice stays auditable -- when no tree is
partially damaged the two are related by the exact constant ``valid_fraction``.

Usage:
    python3.10 scripts/exp/routing_cache.py
    python3.10 scripts/exp/routing_cache.py --envs MiniGrid-Corner-v0

Run under python3.10, NOT ./safety_gym_venv/bin/python -- the venv's numpy/SB3 are too
old to deserialize these checkpoints (load_split_rl asserts this).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import (build_env, ensemble_density_scan,
                                             load_split_rl)
from scripts.exp.routing_figure import CKPT_STEPS, NICE, rollout
from scripts.exp.routing_table import enumerate_states

SCHEMA_VERSION = 2


def varied_columns(varied, env_name):
    """Flatten the per-env 'varied' field to two int columns.

        Corner   heading                  -> (d, -1)
        Fragile  carrying                 -> (0/1, -1)
        Dynamic  the ball's cell          -> (bx, by)
    """
    if 'Dynamic' in env_name:
        return (np.array([v[0] for v in varied], dtype=np.int32),
                np.array([v[1] for v in varied], dtype=np.int32))
    return (np.array([int(v) for v in varied], dtype=np.int32),
            np.full(len(varied), -1, dtype=np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-FragileCrossing-v0',
                             'MiniGrid-DynamicCrossing-v0'])
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--max_steps', type=int, default=300)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='results/interpretability')
    ap.add_argument('--tile', type=int, default=32)
    args = ap.parse_args()

    from minigrid.core.world_object import Lava
    from env.safety.utils import Ice

    os.makedirs(args.out, exist_ok=True)
    for env_name in args.envs:
        print(f'\n=== {NICE[env_name]} ===')
        vec_env, wrapped = build_env(env_name, 0)
        un = wrapped.unwrapped
        wrapped.reset(seed=0)
        ckpt = (f'saved_models/minigrid/minigrid/{env_name}/split_rl/'
                f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
        model = load_split_rl(ckpt, vec_env, args.device)
        model.set_random_seed(0)

        wrapped.reset(seed=0)
        obs, lab, keys, varied = enumerate_states(wrapped, un, env_name)
        # enumerate_states leaves the agent parked wherever it finished; reset so the
        # grid, the ball and the agent are back to the state the figures describe.
        wrapped.reset(seed=0)
        traj = rollout(model, wrapped, args.episodes, args.max_steps, 0)
        wrapped.reset(seed=0)

        # One scan for both state sets: the ensemble read is the expensive part and it
        # does not depend on which states are being scored.
        n_enum = len(obs)
        r = ensemble_density_scan(model, np.concatenate([obs, traj['obs']], axis=0))
        e, t = slice(0, n_enum), slice(n_enum, None)
        ep0 = traj['ep'] == traj['ep'][0]

        # keys are (x, y) for Corner and (x, y, d) elsewhere; normalise to three columns.
        kx = np.array([k[0] for k in keys], dtype=np.int32)
        ky = np.array([k[1] for k in keys], dtype=np.int32)
        kd = np.array([k[2] if len(k) > 2 else -1 for k in keys], dtype=np.int32)
        va, vb = varied_columns(varied, env_name)

        hz = Ice if 'Fragile' in env_name else Lava
        hazard = np.array([[isinstance(un.grid.get(x, y), hz) for x in range(un.width)]
                           for y in range(un.height)])
        out = os.path.join(args.out, f'{NICE[env_name].lower()}.npz')
        np.savez_compressed(
            out, schema_version=SCHEMA_VERSION, estimator='zerofill',
            env_name=env_name, nice=NICE[env_name], ckpt_path=ckpt,
            kx=kx, ky=ky, kd=kd, va=va, vb=vb, label=lab,
            # `score` is the primary estimator; both are kept for the validation script.
            score=r['score_zerofill'][e],
            score_zerofill=r['score_zerofill'][e], score_masked=r['score_masked'][e],
            dens_zerofill=r['dens_zerofill'][e], dens_masked=r['dens_masked'][e],
            votes=r['votes'][e],
            traj_x=traj['x'][ep0], traj_y=traj['y'][ep0], traj_dir=traj['dir'][ep0],
            traj_carry=traj['carry'][ep0], traj_label=traj['label'][ep0],
            traj_score=r['score_zerofill'][t][ep0],
            traj_score_zerofill=r['score_zerofill'][t][ep0],
            traj_score_masked=r['score_masked'][t][ep0],
            traj_votes=r['votes'][t][ep0],
            n_trees=r['n_trees'], n_trees_total=r['n_trees'],
            n_trees_dead=r['n_dead'], n_trees_mixed=r['n_mixed'],
            valid_fraction=r['valid_fraction'], extract_path=r['path'],
            hazard=hazard, width=un.width, height=un.height, tile=args.tile,
            img_color=un.grid.render(args.tile, un.agent_pos, un.agent_dir),
            img_plain=un.grid.render(args.tile, None, None))
        s = r['score_zerofill'][e]
        pos = lab > 0
        print(f'  {len(lab)} enumerated states, {int(pos.sum())} labelled | '
              f'cost density {s[pos].mean():.4f} vs {s[~pos].mean():.4f} '
              f'({s[pos].mean() / max(s[~pos].mean(), 1e-12):.1f}x)')
        print(f'  -> {out}')


if __name__ == '__main__':
    main()
