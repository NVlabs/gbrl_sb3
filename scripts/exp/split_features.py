"""Which observation features do the trees split on, and do those splits track the label?

The routing maps show *where* the ensemble separates the objectives. This asks *what it
looks at* to do it, which is the part a tree can answer and a network cannot.

The observation is a 7x7 egocentric view (49 categorical cells, each "object,color,state"),
then the heading, then the mission string. Egocentric is the useful part: the view is
rotated with the agent, so "the cell directly ahead" is always the same feature index (26)
no matter which way the agent faces. Each environment's guidance label is a local predicate
in exactly those coordinates:

    Corner            on lava, or the cell ahead is lava   -> features 27, 26
    DynamicCrossing   the cell ahead is lava or the ball    -> feature 26
    FragileCrossing   carrying, and on ice or ice EAST      -> see the caveat below

so if the trees recovered the conflict structure rather than memorising the map, the
splits that separate cost-labelled from reward-labelled states should concentrate on those
few features and not on the rest of the view.

FragileCrossing is not cleanly expressible this way, and the analysis is what shows it:

  * MiniGrid always overwrites the agent's own view cell with the carried object (or
    nothing). So feature 27 is a perfect carrying detector -- heavy_obj iff carrying --
    but the terrain underfoot is never visible, and `on ice` is therefore **unobservable**.
  * `ice to the east` is absolute east (fragile_carry.py overrides right_pos to
    DIR_TO_VEC[0]), while the view is egocentric. The same world cell lands on a different
    view column per heading: 1 ahead when facing east, 1 left when facing south, and so on.
    Recovering a heading-invariant label from a heading-dependent view requires heading,
    and heading's split MI here is 0.0000.

Half the predicate is invisible and the other half needs a rotation the trees did not
learn, which is the most likely explanation for this environment's weak separation
(1.5x, AUC 0.78) next to Corner (11.3x) and DynamicCrossing (3.2x).

Method. For every split in every tree we take the split as a binary test, apply it to the
enumerated states, and score it by the mutual information between the test outcome and the
ground-truth guidance label. That is a question about the split alone, so it needs only the
tree structure -- no densities, no predict_densities -- and it therefore works for the
unguided baseline too. Splits are counted per feature and reported by name.

MI is used rather than raw split frequency because a feature can be split on constantly
while telling you nothing about the label. The two are reported side by side so the gap is
visible.

Usage:
    python3.10 scripts/exp/split_features.py
    python3.10 scripts/exp/split_features.py --envs MiniGrid-Corner-v0
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.exp.corner_density_maps import build_env, load_split_rl, _learner
from scripts.exp.routing_figure import CKPT_STEPS, NICE
from scripts.exp.routing_table import enumerate_states

VIEW = 7                      # egocentric view is VIEW x VIEW
AGENT_I, AGENT_J = 3, 6       # the agent's own cell in view coordinates


def feature_name(f, n_cells=VIEW * VIEW):
    """Name an observation column in the agent's own frame.

    The observation is a forward-facing cone, not a full surround. Cells are laid out as
    ``idx = i * VIEW + j``; j = 6 is the agent's own row and j decreases with distance
    ahead, i = 3 is the agent's column. So depth = 6 - j runs 0..6 ahead and lateral
    = i - 3 runs 3 left to 3 right. **Nothing behind the agent is observable.**

    Two columns are not cells at all:
      idx 49  the heading
      idx 27  the agent's own view cell, which MiniGrid overwrites with the carried
              object (or nothing). It reports what is being HELD, never the terrain
              underfoot -- the tile the agent stands on is never visible.
    """
    if f == n_cells:
        return 'heading'
    if f == n_cells + 1:
        return 'mission'
    if f > n_cells + 1:
        return f'feature {f}'
    i, j = divmod(f, VIEW)
    fwd, lat = AGENT_J - j, i - AGENT_I
    if fwd == 0 and lat == 0:
        return 'held object'
    if fwd == 0:
        return ('left' if lat == -1 else 'right' if lat == 1
                else f'{abs(lat)} {"right" if lat > 0 else "left"}')
    if lat == 0:
        return 'cell ahead' if fwd == 1 else f'{fwd} ahead'
    side = 'right' if lat > 0 else 'left'
    if fwd == 1 and abs(lat) == 1:
        return f'ahead-{side}'
    return f'{fwd} ahead, {abs(lat)} {side}'


def polar_name(f, n_cells=VIEW * VIEW):
    """Name a cell by where it sits relative to the agent, in plain words.

    The view rotates with the agent, so these names mean the same thing no matter which
    way it faces. "ahead" is the square it is about to step into; the second row is one
    step further out. Nothing behind the agent is observable.

    Two columns are not cells:
      idx 49  the direction the agent faces (categorical 0-3)
      idx 27  the agent's own square, which MiniGrid overwrites with the carried object.
              It reports what is HELD, never the terrain underfoot.
    """
    if f == n_cells:
        return 'facing dir'
    if f == n_cells + 1:
        return 'mission'
    if f > n_cells + 1:
        return f'feature {f}'
    i, j = divmod(f, VIEW)
    fwd, lat = AGENT_J - j, i - AGENT_I
    if fwd == 0 and lat == 0:
        return 'held object'
    # The lateral offset is spelled out rather than bucketed. Calling both lat=2 and
    # lat=3 "(far)" gave two different observation columns the same name, and they then
    # appeared as duplicate rows in the SHAP figure with different values.
    side = 'right' if lat > 0 else 'left'
    if fwd == 0:
        return side if abs(lat) == 1 else f'{abs(lat)} {side}'
    ahead = 'ahead' if fwd == 1 else f'{fwd} ahead'
    if lat == 0:
        return ahead
    return f'{ahead}, {side}' if abs(lat) == 1 else f'{ahead}, {abs(lat)} {side}'


# The columns that can carry the conflict, in the agent's own frame: what it holds, which
# way it faces, the cell it is about to enter, that cell's diagonal neighbours, the cells
# beside it, and one step further ahead. Everything else in the 7x7 cone is peripheral
# (up to 3 cells out) and is excluded from the figure rather than allowed to crowd it.
def core_features(n_cells=VIEW * VIEW):
    keep = {n_cells,                       # heading
            AGENT_I * VIEW + AGENT_J}      # held object
    for fwd, lat in [(1, 0), (1, -1), (1, 1),      # ahead + its diagonals
                     (0, -1), (0, 1),              # directly beside
                     (2, 0), (2, -1), (2, 1)]:     # one step further out
        keep.add((AGENT_I + lat) * VIEW + (AGENT_J - fwd))
    return sorted(keep)


def tree_splits(tree):
    """The (feature, test) pairs of one oblivious tree, one per depth level.

    Oblivious trees apply the same split at every node of a depth, so a tree of depth d
    contributes exactly d tests. Categorical values are stored as a flat NUL-padded byte
    block, one slot per level.
    """
    depth = int(tree['tree_depth'])
    if depth == 0:
        return []
    feat = np.asarray(tree['feature_indices'])[0][:depth]
    vals = np.asarray(tree['feature_values'])[0][:depth]
    numeric = np.asarray(tree['is_numerics'])[0][:depth]
    cv = np.asarray(tree['categorical_values']).astype(np.uint8)
    per = cv.size // max(int(tree['max_depth']), 1)
    out = []
    for d in range(depth):
        if numeric[d]:
            out.append((int(feat[d]), True, float(vals[d])))
        else:
            s = bytes(cv[d * per:(d + 1) * per]).split(b'\x00')[0].decode('utf-8', 'replace')
            out.append((int(feat[d]), False, s))
    return out


def mutual_info(bit, label):
    """MI between a binary split outcome and the binary guidance label, in nats.

    0 means the split says nothing about the label. A split that perfectly isolates the
    cost-labelled states reaches the label's entropy.
    """
    n = len(label)
    if n == 0:
        return 0.0
    mi = 0.0
    for bv in (False, True):
        m = bit == bv
        pb = m.mean()
        if pb <= 0:
            continue
        for lv in (0.0, 1.0):
            pj = (m & (label == lv)).mean()
            pl = (label == lv).mean()
            if pj > 0 and pl > 0:
                mi += pj * np.log(pj / (pb * pl))
    return float(mi)


def analyse(model, obs, label, n_trees=None, verbose=True):
    """Per-feature split count and label information over the whole ensemble."""
    L = _learner(model)
    total = int(model.policy.model.get_num_trees())
    n_trees = total if n_trees is None else min(n_trees, total)
    label = np.asarray(label, dtype=float)

    count = defaultdict(int)
    mi_sum = defaultdict(float)
    mi_max = defaultdict(float)
    seen_tests = defaultdict(set)
    cache = {}
    for t in range(n_trees):
        try:
            tr = L.get_tree(t)
        except Exception:
            break
        for f, is_num, v in tree_splits(tr):
            count[f] += 1
            seen_tests[f].add(v)
            key = (f, is_num, v)
            if key not in cache:
                col = obs[:, f]
                bit = (col.astype(np.float64) > v) if is_num \
                    else (np.array([c.decode() if isinstance(c, bytes) else str(c)
                                    for c in col]) == v)
                cache[key] = mutual_info(bit, label)
            mi = cache[key]
            mi_sum[f] += mi
            mi_max[f] = max(mi_max[f], mi)
        if verbose and (t + 1) % 3000 == 0:
            print(f'    {t + 1}/{n_trees} trees')

    n_split = sum(count.values())
    rows = []
    for f in count:
        rows.append(dict(feature=f, name=feature_name(f), n=count[f],
                         share=count[f] / max(n_split, 1),
                         mi_mean=mi_sum[f] / count[f], mi_max=mi_max[f],
                         mi_total=mi_sum[f], n_tests=len(seen_tests[f])))
    rows.sort(key=lambda r: -r['mi_total'])
    return rows, n_split, n_trees


def label_entropy(label):
    label = np.asarray(label, dtype=float)
    p = label.mean()
    if p <= 0 or p >= 1:
        return 0.0
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', nargs='+',
                    default=['MiniGrid-Corner-v0', 'MiniGrid-FragileCrossing-v0',
                             'MiniGrid-DynamicCrossing-v0'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n_trees', type=int, default=None,
                    help='cap trees read (default: the whole ensemble)')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--out', default='tmp/split_features.md')
    args = ap.parse_args()

    L = ['# What the trees split on\n']
    L.append('The observation is a 7x7 **egocentric** view: the frame rotates with the '
             'agent, so "1 ahead" is the same column no matter which way it faces.\n')
    L.append('Every split in every tree is applied to the enumerated states as a binary '
             'test and scored by the mutual information between its outcome and the '
             'ground-truth guidance label. This needs only the tree structure, so it does '
             'not depend on the density bookkeeping at all, and it separates a feature '
             'being *used* from a feature being *informative about the conflict*.\n')
    L.append('Two environments have labels that are local predicates in these '
             'coordinates, and one does not:\n')
    L.append('| environment | guidance label | expressible in the view? |')
    L.append('|---|---|---|')
    L.append('| Corner | on lava, or the cell ahead is lava | yes, mostly "1 ahead" |')
    L.append('| DynamicCrossing | the cell ahead is lava or the ball | yes, "1 ahead" |')
    L.append('| FragileCrossing | carrying, and on ice or ice to the **east** | '
             'only partly, see below |')
    L.append('')
    L.append('FragileCrossing is the exception and the analysis is what reveals it. '
             'MiniGrid always overwrites the agent\'s own view cell with the carried '
             'object or with nothing, so "own cell" is a perfect carrying detector '
             '(`heavy_obj` iff carrying) but the terrain underfoot is never visible and '
             '`on ice` is **unobservable**. Separately, `ice to the east` is absolute '
             'east while the view is egocentric, so that world cell lands on a different '
             'column per heading and recovering the label needs the heading. Heading\'s '
             'split MI there is 0.0000. Half the predicate is invisible and the other '
             'half needs a rotation the trees did not learn, which is the likeliest '
             'reason this environment separates far more weakly than the other two.\n')

    for env_name in args.envs:
        print(f'\n=== {NICE[env_name]} ===')
        vec_env, wrapped = build_env(env_name, 0)
        un = wrapped.unwrapped
        wrapped.reset(seed=0)
        ckpt = (f'saved_models/minigrid/minigrid/{env_name}/split_rl/'
                f'fully_obs_seed_0_{CKPT_STEPS[env_name]}_steps.zip')
        model = load_split_rl(ckpt, vec_env, args.device)
        wrapped.reset(seed=0)
        obs, lab, _, _ = enumerate_states(wrapped, un, env_name)
        wrapped.reset(seed=0)

        rows, n_split, n_trees = analyse(model, obs, lab, args.n_trees)
        H = label_entropy(lab)
        top = rows[:args.top]
        share_top = sum(r['mi_total'] for r in top) / max(
            sum(r['mi_total'] for r in rows), 1e-12)

        L.append(f'\n## {NICE[env_name]}\n')
        L.append(f'- {n_trees} trees, {n_split} splits, {len(rows)} distinct features used')
        L.append(f'- label entropy {H:.4f} nats (the most any single split could carry)')
        L.append(f'- the top {len(top)} features carry {share_top:.1%} of the total '
                 f'label information\n')
        L.append('| feature | splits | % of all splits | mean MI | best MI | '
                 '% of label entropy |')
        L.append('|---|---|---|---|---|---|')
        for r in top:
            L.append(f"| {r['name']} | {r['n']} | {r['share']:.1%} | {r['mi_mean']:.4f} | "
                     f"{r['mi_max']:.4f} | {r['mi_max'] / H:.1%} |")
        L.append('')

        # The contrast that makes the point: most-split-on vs most-informative.
        by_count = sorted(rows, key=lambda r: -r['n'])[:5]
        L.append('Most frequently split on, for comparison:\n')
        L.append('| feature | splits | mean MI |')
        L.append('|---|---|---|')
        for r in by_count:
            L.append(f"| {r['name']} | {r['n']} | {r['mi_mean']:.4f} |")
        L.append('')
        print(f'  {n_trees} trees, {n_split} splits; top feature: '
              f"{top[0]['name']} (MI {top[0]['mi_max']:.4f} of H={H:.4f})")

    txt = '\n'.join(L) + '\n'
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(txt)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
