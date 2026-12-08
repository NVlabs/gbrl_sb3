"""Validate the routing-density extraction against the ground-truth guidance labels.

The figures claim the trees route conflict-relevant states to cost leaves. That claim
rests on a number pulled out of the ensemble, and the extraction has choices in it --
which trees to read, and how to decode an all-ones density row. This script uses the
per-state ground-truth label (which we know exactly, from the environment) to certify
the extraction rather than assert it.

Two estimators are compared throughout:

  zerofill  an all-ones tree had a 100%-reward-labelled minibatch, so its true density
            is the one-hot [1,0]. Counting it is the unbiased estimator of "fraction of
            all training samples that were cost-labelled". PRIMARY.
  masked    those trees do not vote. Estimates the conditional quantity "...among trees
            whose minibatch contained at least one cost sample". Only justified if
            all-ones meant *empty leaf*, which is absent from these checkpoints.

The load-bearing test is section 4: if the two estimators are related by the same
scalar within the reward-labelled group and within the cost-labelled group, then the
decoding choice is a pure rescale and no conclusion in the paper can depend on it.
A group-dependent scalar would mean vote counts vary by state and the comparison is
unsound.

Usage:
    python3.10 scripts/exp/routing_validation.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

ORDER = ['corner', 'fragilecrossing', 'dynamiccrossing']
EST = ['zerofill', 'masked']
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ statistics
def auc(score, label):
    """Mann-Whitney AUC: P(score of a cost state > score of a reward state)."""
    pos, neg = score[label > 0], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def auc_ci(score, label, n_boot=2000):
    """Bootstrap 95% CI over states. Corner has ~31 positives; a bare AUC is not
    reportable without this."""
    n = len(score)
    out = []
    for _ in range(n_boot):
        i = RNG.integers(0, n, n)
        if label[i].sum() == 0 or (label[i] == 0).sum() == 0:
            continue
        out.append(auc(score[i], label[i]))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out \
        else (float('nan'), float('nan'))


def perm_p(score, label, n_perm=10000, groups=None):
    """Permutation p-value for the observed AUC.

    groups=None shuffles labels globally. groups=<array of group ids> shuffles only
    WITHIN each group -- with groups = position, that is the direct test of "is the
    model just memorising location?", because position is held fixed under the null.
    """
    obs = auc(score, label)
    if not np.isfinite(obs):
        return float('nan')
    cnt = 0
    lab = label.copy()
    if groups is None:
        for _ in range(n_perm):
            cnt += auc(score, RNG.permutation(lab)) >= obs
    else:
        idx_by_g = [np.where(groups == g)[0] for g in np.unique(groups)]
        for _ in range(n_perm):
            sh = lab.copy()
            for ix in idx_by_g:
                if len(ix) > 1:
                    sh[ix] = RNG.permutation(sh[ix])
            cnt += auc(score, sh) >= obs
    return (cnt + 1) / (n_perm + 1)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float('nan')


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float('nan')
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float('nan')


def fit_scale(x, y):
    """Least-squares y = a*x + b, plus R^2."""
    if len(x) < 2:
        return float('nan'), float('nan'), float('nan')
    a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    ss = ((y - y.mean()) ** 2).sum()
    return float(a), float(b), float(1 - (resid ** 2).sum() / ss) if ss > 0 else 1.0


def group_keys(z):
    """The key held fixed in the matched control: cell for Corner, cell+heading else."""
    if str(z['nice']).lower() == 'corner':
        return np.array([f'{x},{y}' for x, y in zip(z['kx'], z['ky'])])
    return np.array([f'{x},{y},{d}' for x, y, d in zip(z['kx'], z['ky'], z['kd'])])


def matched_pairs(score, label, keys):
    """(reward_mean, cost_mean) per key group that contains both labels."""
    from collections import defaultdict
    g = defaultdict(lambda: [[], []])
    for k, l, s in zip(keys, label, score):
        g[k][int(l > 0)].append(s)
    return [(float(np.mean(v[0])), float(np.mean(v[1])))
            for v in g.values() if v[0] and v[1]]


# ------------------------------------------------------------------ report
def analyse(z, L):
    name = str(z['nice'])
    label = np.asarray(z['label'])
    keys = group_keys(z)
    pos, neg = label > 0, label == 0
    v = float(z['valid_fraction'])

    L.append(f'\n## {name}\n')

    # --- 1. ensemble health -------------------------------------------------
    votes = np.asarray(z['votes'], dtype=float)
    L.append('**Ensemble health.** How much of the ensemble actually voted.\n')
    L.append(f"- trees {int(z['n_trees_total'])} | all-ones {int(z['n_trees_dead'])} | "
             f"partially damaged {int(z['n_trees_mixed'])} | valid fraction {v:.4f}")
    L.append(f"- extraction path: `{str(z['extract_path'])}`")
    L.append(f'- votes per state: min {votes.min():.0f}, median {np.median(votes):.0f}, '
             f'max {votes.max():.0f}')
    vp, vn = votes[pos].mean(), votes[neg].mean()
    same = abs(vp - vn) < 1e-9
    L.append(f'- votes by ground-truth group: cost-labelled {vp:.1f}, '
             f'reward-labelled {vn:.1f} -> '
             f'{"identical (no state-dependent subsampling)" if same else "**DIFFER**"}')
    if int(z['n_trees_mixed']) == 0:
        L.append('- no tree is partially damaged, so a dead tree is dead in every leaf '
                 'and no state can dodge it. Vote counts are constant by construction.')
    L.append('')

    # --- 2/3. separation and discrimination, per estimator -------------------
    L.append('**Separation by ground-truth label.**\n')
    L.append('| estimator | cost-labelled | reward-labelled | ratio | Cohen d | AUC '
             '| AUC 95% CI | p (global) | p (position-held) |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    stats = {}
    for est in EST:
        s = np.asarray(z[f'score_{est}'], dtype=float)
        stats[est] = s
        m1, m0 = s[pos].mean(), s[neg].mean()
        a = auc(s, label)
        lo, hi = auc_ci(s, label)
        p_g = perm_p(s, label, 4000)
        p_s = perm_p(s, label, 4000, groups=keys)
        L.append(f'| {est} | {m1:.4f} | {m0:.4f} | {m1 / max(m0, 1e-12):.1f}x | '
                 f'{cohens_d(s[pos], s[neg]):.2f} | {a:.4f} | [{lo:.3f}, {hi:.3f}] | '
                 f'{p_g:.2e} | {p_s:.2e} |')
    L.append('')
    L.append('*p (position-held)* shuffles the label only within states that share a '
             'position, so position carries no information under that null. It is the '
             'direct test of "is the model just memorising location?".\n')

    # --- 4. estimator-equivalence certificate -------------------------------
    zf, mk = stats['zerofill'], stats['masked']
    L.append('**Estimator equivalence.** Is the decoding choice a pure rescale?\n')
    rho = spearman(zf, mk)
    a1, b1, r1 = fit_scale(mk[pos], zf[pos])
    a0, b0, r0 = fit_scale(mk[neg], zf[neg])
    L.append(f'- Spearman rho(zerofill, masked) = {rho:.6f}')
    L.append(f'- fit within cost-labelled states:   a1 = {a1:.6f}, b = {b1:+.2e}, '
             f'R2 = {r1:.6f}')
    L.append(f'- fit within reward-labelled states: a0 = {a0:.6f}, b = {b0:+.2e}, '
             f'R2 = {r0:.6f}')
    L.append(f'- |a1 - a0| = {abs(a1 - a0):.2e}   (theory: both equal '
             f'valid_fraction = {v:.6f})')
    ok = abs(a1 - a0) < 1e-3 and abs(rho - 1.0) < 1e-6
    L.append(f'- verdict: **{"pure rescale" if ok else "NOT a pure rescale"}** -- '
             + ('the two estimators induce identical rankings and differ by one '
                'constant that is the same in both ground-truth groups, so no '
                'conclusion depends on the choice.'
                if ok else
                'the scalar differs between groups, so the estimators are NOT '
                'interchangeable and the choice must be justified on its own terms.'))
    L.append('')

    # --- 5. matched control --------------------------------------------------
    L.append('**Matched control** -- position held fixed, only the guidance condition '
             'varies.\n')
    L.append('| estimator | groups | reward-labelled | cost-labelled | ratio | '
             'groups sloping up | sign test p |')
    L.append('|---|---|---|---|---|---|---|')
    for est in EST:
        mp = matched_pairs(stats[est], label, keys)
        if not mp:
            L.append(f'| {est} | 0 | - | - | - | - | - |')
            continue
        r0_, r1_ = np.array([p[0] for p in mp]), np.array([p[1] for p in mp])
        up = int((r1_ > r0_).sum())
        # two-sided exact binomial under p=0.5
        from math import comb
        n = len(mp)
        pv = min(1.0, 2 * sum(comb(n, k) for k in range(up, n + 1)) / 2 ** n)
        L.append(f'| {est} | {n} | {r0_.mean():.4f} | {r1_.mean():.4f} | '
                 f'{r1_.mean() / max(r0_.mean(), 1e-12):.1f}x | {up}/{n} | {pv:.2e} |')
    L.append('')

    # --- 6. absolute scale ---------------------------------------------------
    hazard = np.asarray(z['hazard'], dtype=bool)
    on_haz = np.array([hazard[y, x] for x, y in zip(z['kx'], z['ky'])])
    L.append('**Absolute scale.**\n')
    L.append('| estimator | max | on hazard | off hazard |')
    L.append('|---|---|---|---|')
    for est in EST:
        s = stats[est]
        oh = s[on_haz].mean() if on_haz.any() else float('nan')
        L.append(f'| {est} | {s.max():.4f} | {oh:.4f} | {s[~on_haz].mean():.4f} |')
    L.append('')
    L.append(f'Ratio of the two estimators is {np.median(zf / np.maximum(mk, 1e-12)):.6f}'
             f' against valid_fraction {v:.6f}. Under zerofill the achievable ceiling '
             f'is {v:.3f}, not 1.0, because that share of the ensemble saw only '
             f'reward-labelled minibatches.\n')
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/interpretability')
    ap.add_argument('--out', default='tmp/routing_validation.md')
    args = ap.parse_args()

    L = ['# Does the routing number mean what the figures claim?\n']
    L.append('Every statistic below uses the per-state ground-truth guidance label from '
             'the environment. The label is never given to the model at evaluation; it '
             'is used here only as the yardstick the extraction is measured against.\n')

    vfrac = {}
    for nm in ORDER:
        p = os.path.join(args.cache, f'{nm}.npz')
        if not os.path.exists(p):
            print(f'  skipping {nm}: no cache at {p}')
            continue
        z = np.load(p, allow_pickle=True)
        if 'score_masked' not in z:
            raise RuntimeError(
                f'{p} is schema v1; re-run scripts/exp/routing_cache.py first')
        # regression guards
        assert np.asarray(z['votes']).min() > 0, f'{nm}: a state had no voting tree'
        dm = np.asarray(z['dens_masked'])
        assert np.abs(dm.sum(1) - 1).max() < 1e-3, f'{nm}: masked densities not a distribution'
        analyse(z, L)
        vfrac[str(z['nice'])] = float(z['valid_fraction'])

    if vfrac:
        L.append('\n## Cross-environment note\n')
        L.append('| environment | valid fraction | zerofill ceiling |')
        L.append('|---|---|---|')
        for k, v in vfrac.items():
            L.append(f'| {k} | {v:.4f} | {v:.3f} |')
        L.append('')
        L.append('The valid fraction differs per environment because it reflects how '
                 'often a training minibatch contained any cost-labelled sample. Under '
                 'zerofill the environments therefore top out at different values, '
                 'which must be stated wherever they share a colour axis. This is a '
                 'real property of the runs -- a safer agent produces more all-reward '
                 'minibatches -- not an artefact of the extraction.\n')

    txt = '\n'.join(L) + '\n'
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(txt)
    print(txt)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
