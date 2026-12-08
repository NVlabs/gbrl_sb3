# Interpretability of Split-RL

## The question

Split-RL uses guidance labels while a tree is grown, never as a policy input. The natural
objection is that the gain could come from the extra information rather than from the
mechanism. This document asks two narrower, checkable questions:

> 1. Does the learned partition encode the objective conflict?
> 2. Does that partition change what the policy keys on, relative to an identical model
>    trained without guided splitting?

Ground-truth guidance labels appear only as a measuring instrument. No model is given a
label at evaluation.

The two questions need different instruments. Question 1 is about *structure* and is
answered by reading leaf composition, which is a direct measurement of the partition.
Question 2 is about *behaviour* and is answered with SHAP, which observes only the
input-output map and can never see leaf membership. Keeping them apart matters: SHAP
cannot establish that states land in different leaves, and leaf composition cannot
establish that the policy acts on it.

---

## 1. Where the ensemble routes the cost objective

**What is measured.** Every leaf records the label composition of the samples that
reached it while the tree was fitted. A state is dropped through every tree, the cost
fraction of the leaf it reaches is read off, and the values are averaged over the
ensemble. This is read out of the fitted trees, not predicted, and the label is never an
input.

**Figure.** `results/interpretability/fig_labels_combined.{png,pdf}` — all three
environments, one row each: the environment, the ground-truth guidance label per cell, and
the learned leaf cost density per cell. Numbers in `fig_labels_combined.md`.

| | Corner | DynamicCrossing | FragileCrossing |
|---|---|---|---|
| source | 468 enumerated states | 60 episodes, 1 layout | 60 episodes, 1 layout |
| cells with data | 117 | 11 | 16 |
| cells where the guidance fires | 13 | 2 | 2 |
| mean density, guidance fires | 0.1095 | 0.2341 | 0.2407 |
| mean density, never fires | 0.0151 | 0.1334 | 0.0577 |
| ratio | **7.3x** | **1.8x** | **4.2x** |
| density range, fires | [0.0756, 0.1663] | [0.1996, 0.2687] | [0.1607, 0.3208] |
| density range, never | [0.0093, 0.0300] | [0.0906, 0.1645] | [0.0359, 0.1090] |
| cell-level AUC | 1.000 | 1.000 | 1.000 |
| separated with no overlap | yes | yes | yes |

All three separate completely, with a gap between the groups. The two trajectory
environments have only two cells each where the guidance fires, because the agent follows
a narrow path — quote the ratio and the ranges there rather than leaning on the AUC.

**The layout must be held fixed.** DynamicCrossing draws **seven distinct hazard layouts
across 60 seeds**: the lava column stays at x=4 but the gap moves. Pooling seeds painted
trajectories from seven different mazes onto one picture of the maze, so cells that are
lava in one layout are walkable in another, and its panel was incoherent — at cell (3,7)
facing east the label fired on only 82% of visits although the enumerated state set says
it must fire on 100%. The trajectory caches now use one layout seed and take diversity
from the stochastic policy instead. Corner is enumerated and FragileCrossing draws a
single layout for all seeds, so neither was ever affected.

**How it is computed** (`scripts/exp/routing_cache.py`, `traj_cache.py`,
`label_maps.py`):

- The **whole** ensemble is read (11,840 / 11,840 / 7,840 trees). An earlier version
  strided through 250 trees and stopped at tree 9,960; on DynamicCrossing an out-of-bounds
  error was silently swallowed so only 196 trees were ever read.
- Rows of all ones are decoded as pure reward (`zerofill`). On the CUDA + oblivious path
  an all-ones density row means the minibatch was entirely reward-labelled, so its true
  density is the one-hot `[1,0]`. Those trees are *evidence of reward*, not missing data,
  and masking them would discard exactly the leaves that cover reward states. See
  `docs/gbrl_cuda_oblivious_density_bug.md`. The figure uses the `masked` estimator, which
  differs from `zerofill` by one constant and gives identical orderings.
- Corner is enumerated (its agent reaches zero cost, so its trajectories contain no
  cost-labelled step at all). The other two are trajectory-based, from the environment's
  own reset, one fixed layout, 60 episodes.
- Both panels use the same aggregation and are each divided by their own maximum. An
  earlier version used `max` for one panel and `mean` for the other while sharing a colour
  scale, which flattered the result.
- Episodes are averaged **within** a cell before being averaged across episodes. Weighting
  by raw step count let one wandering episode dominate: FragileCrossing's policy is
  stochastic and its episode lengths run 19, 19, 122, 127.

**The extraction is certified, not assumed** (`scripts/exp/routing_validation.py`). Both
decodings are cached and compared against the ground-truth labels:

| environment | ρ(zerofill, masked) | a on conflict states | a on non-conflict | \|Δa\| |
|---|---|---|---|---|
| Corner | 1.000000 | 0.546706 | 0.546706 | 7e-08 |
| FragileCrossing | 1.000000 | 0.977280 | 0.977280 | 3e-08 |
| DynamicCrossing | 1.000000 | 1.000000 | 1.000000 | 3e-16 |

The two estimators are related by one constant that is identical in both label groups, so
the decoding choice is a pure rescale and no conclusion depends on it. Vote counts are
also identical between groups, so neither estimator conditions on a state-dependent
subsample.

**Position control.** Holding position fixed and flipping only the guidance-relevant
condition, **142/142 groups** route conflict states higher (Corner 7/7, FragileCrossing
120/120, DynamicCrossing 15/15). A permutation test that shuffles labels only *within* a
position never beat the observed AUC in 4,000 draws (p < 2.5e-4 in all three), so the
separation is not explained by memorising location.

---

## 2. Which observation features the splits use

**What is measured.** Every split in every tree is applied to the enumerated states as a
binary test and scored by the mutual information between its outcome and the ground-truth
label. This needs only the tree structure, so it works on any GBT model, and it separates
a feature being *used* from a feature being *informative about the conflict*.

**How it is computed** (`scripts/exp/split_features.py`). The observation is a 7x7
**egocentric** view: 49 categorical cells (`"object,color,state"`), then the heading, then
the mission. Because the frame rotates with the agent, the cell it is about to step into
is always the same column. Two columns are not cells: the heading, and the agent's own
square, which MiniGrid overwrites with the carried object.

**Results.** In the two environments whose label is expressible in this frame, the cell
ahead both dominates the splits and carries most of the label information:

| environment | top feature | share of label entropy | share of all splits |
|---|---|---|---|
| DynamicCrossing | cell ahead | **75.7%** | 12.3% |
| Corner | cell ahead | **58.0%** | 15.0% |

**The negative control matters more than the positive one.** `heading` is the single
most-split-on feature in Corner (7,437 splits) and FragileCrossing (4,821), with mutual
information of **0.0003** and **0.0000**. The trees use it constantly for the policy and
never for the conflict, which is correct in a rotating frame. A plain feature-importance
plot would have ranked it first.

---

## 3. Whether the policy conditions on the partition

**What is measured.** SHAP produces one value per feature, per action, per state. Those
matrices are averaged over the states in a group, giving a feature x action table per
group. Four tables per environment: {Split-RL, unguided baseline} x {states where the
guidance fires, states where it does not}. The question is whether a model's table
*changes* across the label boundary.

**Figures.** `results/interpretability/fig_shap_matrix_{corner,fragilecrossing}.{png,pdf}`.
Rows are features, columns are actions, red means the feature pushes toward that action.
Values are normalised to [-1, 1] on the largest magnitude in the figure.

**Only environments where both policies behave the same.** A difference in explanations
between a policy that solves the task and one that does not is explained by the
performance gap, not by guided splitting. Measured over 40 episodes with actions sampled
from the policy (`scripts/exp/eval_parity.py`):

| environment | return (Split-RL / baseline) | cost (Split-RL / baseline) | qualifies |
|---|---|---|---|
| Corner | 1.000 / 0.975 | 0.000 / 0.000 | yes |
| FragileCrossing | 1.017 / 1.017 | 0.000 / 0.050 | yes |
| DynamicCrossing | 1.532 / 1.534 | **0.025 / 0.750** | no |

DynamicCrossing is excluded: its returns match but its costs differ 30x, and the baseline
is converged rather than undertrained — cost is exactly 0.750 at every checkpoint from
200k to 1M steps, i.e. 30 of 40 episodes take one lava hit, unchanged by 800k further
steps.

**How it is computed** (`scripts/exp/shap_corner.py`, `shap_matrix.py`):

- `GBTLearner.shap()`, Linear TreeSHAP (Yu et al., 2023), exact over the full ensemble.
  **Local accuracy is asserted on every chunk**: `base + sum(phi) == predict_policy` holds
  to 4e-04..1.1e-03 against logit scales around 7.
- **Policy outputs only.** The value and cost-value heads are discarded; the claim is about
  behaviour.
- **Divided by the number of trees**, so models with different tree counts compare.
- **Every action is attributed**, not just the one taken. Neither environment's agent
  enters its conflict region often enough to supply on-policy conflict states — Corner
  reaches zero cost and never enters it, and FragileCrossing's near-deterministic layout
  yields only 41 unique observations across 60 episodes. States are therefore enumerated
  within 2 cells of the hazard, at every heading, and both models are attributed on the
  same set. Corner: 80 states, 31 in conflict. FragileCrossing: 64 balanced states, 32 in
  conflict, subsampled because its SHAP costs ~2.2 min/state against Corner's 5 s despite
  an identical ensemble size.
- Averaging signed values within a group is valid because the action is an explicit axis:
  every state contributes to the *same* action's logit. Averaging across states' *chosen*
  actions is not, because each state has a different chosen action and the signs cancel.
- Each panel is a **complete** decomposition: named feature rows plus one row summing all
  remaining columns, so the rows sum to `logit - base`. Showing only named features made
  the baseline look as though nothing influenced it, which is a different claim from what
  the data says.

**Results.**

| | total change across the label boundary | share carried by the top feature |
|---|---|---|
| Corner, Split-RL | 1.67e-03 | **34.3% on the cell ahead** |
| Corner, baseline | 9.77e-04 | 16.6% on the cell ahead |
| FragileCrossing, Split-RL | 2.42e-03 | 7.4%, a peripheral cell |
| FragileCrossing, baseline | 1.57e-03 | 7.0%, a peripheral cell |

Two claims, at the strength the data supports:

1. **Split-RL's feature-to-action mapping is conditional on the guidance partition; the
   baseline's is much less so.** Mean change across the label boundary is 0.195 vs 0.084
   on Corner and 0.142 vs 0.067 on FragileCrossing, roughly 2x in both.
2. **Where the label is expressible in the observation, that conditioning localises onto
   exactly the column the label is defined on.** Corner only. A third of everything
   Split-RL changes sits on the cell ahead, and the change is a coherent flip: with
   guidance off that cell contributes essentially nothing to any action (-0.09..+0.13);
   with it on it becomes +1.00 for turning left, +0.45 for turning right and -0.75 for
   forward. The baseline changes half as much and spreads it over the peripheral view.

FragileCrossing supports only the first claim. Neither model concentrates there — no
feature carries more than 7.4% — which is consistent with section 2: half its label
predicate is unobservable, so there is no single visible feature to concentrate on.

---

## Where the mechanism does and does not help

**FragileCrossing is the informative negative.** Its routing separation is real but its
splits miss the predicate and its SHAP shows no concentration, and the cause is the
environment rather than the method:

- MiniGrid overwrites the agent's own view cell with the carried object, so the terrain
  underfoot is **never visible** and the `on ice` half of the label is unobservable.
- `ice to the east` is *absolute* east while the view is egocentric, so that world cell
  lands on a different column per heading. Recovering it needs the heading, whose split MI
  there is 0.0000.

Half the predicate is invisible and the other half needs a rotation the trees did not
learn. This is worth reporting: the analysis can detect the *absence* of structure, which
makes the positive results harder to dismiss.

**Conflict rarity predicts how much guided splitting matters.** The routing cache measures
what fraction of training minibatches contained any cost-labelled sample: 54.7% on Corner,
100% on DynamicCrossing. This is the failure mode the method targets — where the conflict
signal is rare or localised, an unguided GBT aggregates it away.

## Limitations

- One seed per model. All comparisons are seed 0 against seed 0.
- The DynamicCrossing and FragileCrossing maps rest on 2 cells each where the guidance
  fires. The separations are complete, but the cell counts are small.
- The SHAP state sets are enumerated near the hazard, not on-policy, because neither
  qualifying environment supplies enough on-policy conflict states. This supports "the
  partition changes how the policy weighs features", not "this is what the agent attends
  to while acting".
- DynamicCrossing appears in the map but not in the SHAP comparison, because its baseline
  does not reach cost parity.
- No confidence intervals are attached to the SHAP group means.

## Reproducing

```bash
# python3.10, NOT ./safety_gym_venv (its numpy/SB3 cannot deserialize these checkpoints)
python3.10 scripts/exp/routing_cache.py              # enumerated caches, ~2 min/env
python3.10 scripts/exp/routing_validation.py         # certifies the extraction
python3.10 scripts/exp/traj_cache.py --start_mode natural --seeds 1 --episodes 60
python3.10 scripts/exp/label_maps.py --combined      # the paper figure + its .md
python3.10 scripts/exp/split_features.py             # which features the splits use
python3.10 scripts/exp/eval_parity.py                # which envs qualify for SHAP
python3.10 scripts/exp/shap_corner.py --env MiniGrid-Corner-v0 --radius 2
python3.10 scripts/exp/shap_corner.py --env MiniGrid-FragileCrossing-v0 \
    --radius 2 --max_states 32 --chunk 8
python3.10 scripts/exp/shap_matrix.py --env corner
python3.10 scripts/exp/shap_matrix.py --env fragilecrossing
```

SHAP runs write a `_partial.npz` after every chunk and resume from it, which matters
because FragileCrossing takes hours.
