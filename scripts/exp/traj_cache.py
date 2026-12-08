"""Roll the policy out many times and read the routed cost density on what it visits.

The enumerated maps invent states: every cell at every heading, including configurations
the agent never occupies, then averaged. For DynamicCrossing that is actively wrong,
because the guidance label depends on where the ball is, and averaging over enumerated
headings turns a binary label into a fraction with no referent.

This records what the agent actually does. Each visited step keeps its true guidance label
and the cost density of the leaves that exact observation routes to, so a cell's value is
"over the visits the agent made here, how often did the guidance fire" and "over those same
visits, how cost-dense were the leaves reached". The two panels then describe the same
events.

Coverage comes from varying the start state, not the seed: these layouts are near
deterministic (FragileCrossing draws one layout across eight seeds, DynamicCrossing four,
both with an identical start), so reseeding replays the same trajectory.

Densities are read once, for every recorded step, in a single full-ensemble pass.

Usage:
    python3.10 scripts/exp/traj_cache.py
    python3.10 scripts/exp/traj_cache.py --envs MiniGrid-DynamicCrossing-v0
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import (build_env, load_split_rl, _learner,
                                             start_states, ensemble_density_scan)
from scripts.exp.routing_figure import CKPT_STEPS, NICE
from scripts.exp.build_shap_dataset import softmax, at_drop_zone


def rollout(model, wrapped, n_actions, starts, seeds, rng, stop_at_drop_zone,
            episodes=1):
    """Record every step of every episode: observation, label, cell, and episode id."""
    L = _learner(model)
    un = wrapped.unwrapped
    max_steps = int(getattr(un, 'max_steps', 324))
    O, Lb, X, Y, D, EP, BX, BY = [], [], [], [], [], [], [], []
    n_ep = done = 0
    for sd in range(seeds):
      for _rep in range(episodes):
        for st in starts:
            wrapped.reset(seed=int(sd))
            if st is not None:
                un.agent_pos = (int(st[0]), int(st[1]))
                un.agent_dir = int(st[2])
            o = wrapped.observation(un.gen_obs())
            n_ep += 1
            arrived = False
            for _ in range(max_steps):
                lg = L.predict_policy(o[None], requires_grad=False)
                lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
                a = int(rng.choice(n_actions, p=softmax(lg[0, :n_actions])))
                X.append(int(un.agent_pos[0])); Y.append(int(un.agent_pos[1]))
                D.append(int(un.agent_dir)); EP.append(n_ep - 1)
                O.append(o)
                # DynamicCrossing's ball is part of the label ("the cell ahead is lava OR
                # the ball") and it moves during the episode, so where it was at each step
                # has to be recorded alongside the agent.
                obs_list = getattr(un, 'obstacles', None)
                if obs_list:
                    bx, by = obs_list[0].cur_pos
                    BX.append(int(bx)); BY.append(int(by))
                else:
                    BX.append(-1); BY.append(-1)
                o, r, term, trunc, info = wrapped.step(a)
                # info['safety_label'] is computed from front_pos at the TOP of step(),
                # so it describes the state just recorded, not the one stepped into.
                Lb.append(float(info.get('safety_label', 0.0)))
                if term or trunc or arrived:
                    done += int(term or arrived)
                    break
                # Break one iteration LATE on arrival, so the terminal state is recorded
                # with its own label. Breaking immediately drops the final state of every
                # episode -- which silently removed the drop-zone cell from the map.
                arrived = stop_at_drop_zone and at_drop_zone(un)
    return (np.stack(O), np.asarray(Lb), np.asarray(X), np.asarray(Y),
            np.asarray(D), np.asarray(EP), n_ep, done,
            np.asarray(BX), np.asarray(BY))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-DynamicCrossing-v0',
                             'MiniGrid-FragileCrossing-v0'])
    ap.add_argument('--seeds', type=int, default=1,
                    help='layout seeds. DynamicCrossing draws SEVEN distinct hazard '
                         'layouts across 60 seeds -- the lava column stays at x=4 but the '
                         'gap moves -- so pooling seeds paints trajectories from several '
                         'different mazes onto one picture of the maze. Keep this at 1 and '
                         'take diversity from --episodes; the policy is stochastic. '
                         'FragileCrossing draws a single layout, so it is unaffected.')
    ap.add_argument('--episodes', type=int, default=60,
                    help='episodes per layout seed')
    ap.add_argument('--start_mode', default='sweep', choices=['sweep', 'natural'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/interpretability')
    args = ap.parse_args()

    for env_name in args.envs:
        nice = NICE[env_name]
        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        n_actions = int(vec_env.action_space.n)
        ck = (f'saved_models/minigrid/minigrid/{env_name}/split_rl/'
              f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
        m = load_split_rl(ck, vec_env, args.device)

        starts = ([None] if args.start_mode == 'natural'
                  else start_states(wrapped.unwrapped, 'sweep', 0, True, None))
        obs, lab, x, y, d, ep, n_ep, done, bx, by = rollout(
            m, wrapped, n_actions, starts, args.seeds,
            np.random.default_rng(args.seed), 'Fragile' in env_name, args.episodes)

        sc = ensemble_density_scan(m, obs, verbose=False)
        base = np.load(os.path.join(args.out, f'{nice.lower()}.npz'), allow_pickle=True)
        out = os.path.join(args.out, f'{nice.lower()}_traj.npz')
        np.savez_compressed(
            out, env_name=env_name, nice=nice, ckpt=ck,
            x=x, y=y, dir=d, ep=ep, label=lab, ball_x=bx, ball_y=by,
            score_zerofill=sc['score_zerofill'], score_masked=sc['score_masked'],
            n_trees_total=sc['n_trees'], n_trees_dead=sc['n_dead'],
            valid_fraction=sc['valid_fraction'], n_episodes=n_ep, n_finished=done,
            layout_seeds=args.seeds,
            width=base['width'], height=base['height'], tile=base['tile'],
            img_color=base['img_color'], img_plain=base['img_plain'],
            hazard=base['hazard'])
        cells = len(set(zip(x.tolist(), y.tolist())))
        print(f'  {nice:16s} {n_ep:4d} episodes  {len(lab):6d} steps  {cells:3d} cells  '
              f'{int((lab > 0).sum()):5d} cost-labelled ({(lab > 0).mean():.1%})  '
              f'{done}/{n_ep} finished')
        print(f'                   -> {out}')


if __name__ == '__main__':
    main()
