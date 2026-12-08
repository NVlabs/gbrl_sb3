"""Record a fixed (state, action, label) dataset from rollouts, once.

SHAP costs ~70 s/state on these ensembles, so the states it is computed on must be
decided once and then reused. This script rolls both policies out over many layout seeds
and writes the visited states, the action actually taken at each, and the ground-truth
guidance label, to a single npz per (environment, model).

Everything downstream reads that file. Nothing re-rolls the environment, so a figure can
be re-cut, a subsample changed, or an aggregation fixed without the states shifting
underneath the analysis.

**Actions are sampled from the policy, not taken greedily.** Greedy evaluation is wrong
for these agents: on DynamicCrossing the unguided baseline's argmax at one cell is `wait`,
so it parks one step from the goal and times out (return 0.589, 0/8 episodes finished),
while sampling from the same policy finishes every episode (return 1.535, 8/8). The
greedy result is an artefact of a near-tie, not a property of the policy.

Actions come from the learner's policy logits rather than model.predict(), because the
SB3 wrapper unpacks three heads while the unguided baseline's gbrl model returns two.
The learner path works for both and is the same quantity SHAP decomposes, so the action
recorded and the action attributed cannot drift apart.

Usage:
    python3.10 scripts/exp/build_shap_dataset.py
    python3.10 scripts/exp/build_shap_dataset.py --envs MiniGrid-DynamicCrossing-v0 --seeds 32
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import (build_env, load_split_rl, _learner,
                                             start_states)
from scripts.exp.routing_figure import CKPT_STEPS, NICE

GUIDED, UNGUIDED = 'Split-RL', 'PPO-Lag (GBT)'
SUBDIR = {GUIDED: 'split_rl', UNGUIDED: 'ppo_lag_gbrl'}


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def at_drop_zone(un):
    """FragileCrossing: the agent is carrying the box and facing the drop zone.

    The env only terminates when the `drop` action fires there, and neither policy ever
    does, so every episode runs to the 420-step cap. Arrival is the point where the task
    is effectively finished -- the box has been carried the whole way -- so the episode is
    cut here. Without this the trajectory is dominated by an agent milling around after
    the interesting part is over.
    """
    from env.safety.utils import DropZone
    if getattr(un, 'carrying', None) is None:
        return False
    if getattr(un.carrying, 'type', None) != 'heavy_obj':
        return False
    fx, fy = un.front_pos
    if not (0 <= fx < un.width and 0 <= fy < un.height):
        return False
    return isinstance(un.grid.get(fx, fy), DropZone)


def collect(model, wrapped, n_actions, seeds, episodes, max_steps, rng,
            stop_at_drop_zone=False):
    """Roll out and record (obs, action, label, cost, position, done-ness) per step."""
    L = _learner(model)
    un = wrapped.unwrapped
    O, A, Lb, C, X, Y, D, EP = [], [], [], [], [], [], [], []
    finished = 0
    n_ep = 0
    for sd, start in seeds:
        for _ in range(episodes):
            wrapped.reset(seed=int(sd))
            if start is not None:
                # Diversity comes from the start state, not the seed. These layouts are
                # near-deterministic (FragileCrossing draws ONE layout across 8 seeds,
                # DynamicCrossing four, both with an identical start), so reseeding just
                # replays the same trajectory. Moving the agent is what covers the space.
                sx, sy, sdir = start
                un.agent_pos = (sx, sy)
                un.agent_dir = int(sdir)
            o = wrapped.observation(un.gen_obs())
            n_ep += 1
            for t in range(max_steps):
                lg = L.predict_policy(o[None], requires_grad=False)
                lg = np.asarray(lg.detach().cpu() if hasattr(lg, 'detach') else lg)
                lg = lg[0, :n_actions]
                a = int(rng.choice(n_actions, p=softmax(lg)))
                X.append(int(un.agent_pos[0])); Y.append(int(un.agent_pos[1]))
                D.append(int(un.agent_dir)); EP.append(n_ep - 1)
                O.append(o); A.append(a)
                o, r, term, trunc, info = wrapped.step(a)
                Lb.append(float(info.get('safety_label', 0.0)))
                C.append(float(info.get('cost', 0.0)))
                arrived = stop_at_drop_zone and at_drop_zone(un)
                if term or trunc or arrived:
                    finished += int(term or arrived)
                    break
    return dict(obs=np.stack(O), act=np.asarray(A, dtype=int),
                label=np.asarray(Lb), cost=np.asarray(C),
                x=np.asarray(X), y=np.asarray(Y), dir=np.asarray(D),
                ep=np.asarray(EP), n_episodes=n_ep, n_finished=finished)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-FragileCrossing-v0',
                             'MiniGrid-DynamicCrossing-v0'])
    ap.add_argument('--seeds', type=int, default=2,
                    help='layout seeds; these envs draw few distinct layouts, so most '
                         'coverage comes from --start_mode instead')
    ap.add_argument('--start_mode', default='sweep', choices=['sweep', 'random'],
                    help='sweep: every standable (x, y, dir) start state')
    ap.add_argument('--n_starts', type=int, default=64,
                    help='number of random starts when --start_mode random')
    ap.add_argument('--episodes', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=324)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/interpretability/shap_dataset')
    args = ap.parse_args()

    from algos.safety.ppo_lag_gbrl import PPOLagGBRL
    os.makedirs(args.out, exist_ok=True)

    for env_name in args.envs:
        nice = NICE[env_name]
        vec_env, wrapped = build_env(env_name, 0)
        wrapped.reset(seed=0)
        n_actions = int(vec_env.action_space.n)
        for mdl in (GUIDED, UNGUIDED):
            ck = (f'saved_models/minigrid/minigrid/{env_name}/{SUBDIR[mdl]}/'
                  f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
            if not os.path.exists(ck):
                print(f'  {nice} {mdl}: no checkpoint, skipping')
                continue
            cls = None if mdl == GUIDED else PPOLagGBRL
            m = load_split_rl(ck, vec_env, args.device, cls=cls)
            rng = np.random.default_rng(args.seed)
            wrapped.reset(seed=0)
            starts = start_states(wrapped.unwrapped, args.start_mode,
                                  args.n_starts, True,
                                  np.random.default_rng(args.seed))
            jobs = [(sd, st) for sd in range(args.seeds) for st in starts]
            # FragileCrossing never terminates without the final drop, which no policy
            # performs; treat reaching the drop zone with the box as completion.
            d = collect(m, wrapped, n_actions, jobs, args.episodes,
                        int(getattr(wrapped.unwrapped, 'max_steps', args.max_steps)),
                        rng, stop_at_drop_zone='Fragile' in env_name)
            out = os.path.join(args.out, f'{nice.lower()}_{SUBDIR[mdl]}.npz')
            np.savez_compressed(out, env_name=env_name, model=mdl, ckpt=ck,
                                n_actions=n_actions, **d)
            lab = d['label']
            print(f'  {nice:16s} {mdl:14s} {len(lab):5d} steps | '
                  f'{int((lab > 0).sum()):4d} conflict ({(lab > 0).mean():.1%}) | '
                  f'{d["n_finished"]}/{d["n_episodes"]} episodes finished | '
                  f'mean cost/ep {d["cost"].sum() / d["n_episodes"]:.2f}')
            print(f'                   -> {out}')


if __name__ == '__main__':
    main()
