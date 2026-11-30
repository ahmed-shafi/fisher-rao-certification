"""
Distribution-level continuum certificate for a probability-averaged ensemble.

Registered before this script ran.

1. Claim served.  Supplementary Lemma S2: for p_bar = mean_k p_k (fixed weights), the Fisher-Rao speed
   of the mixture is at most the weighted RMS of the members' speeds, so with member logit
   bounds ||J_{z_k}|| <= L_k the mixture's speed is <= L_mix ||xdot|| / (2 sqrt 2),
   L_mix = sqrt(mean_k L_k^2).  Hence the grid certificates of the article certify the ENSEMBLE over the whole
   rotation family with remainder L_mix ||x|| dtheta / (4 sqrt 2), and the Le Cam route bounds the
   total-variation change of the ensemble's predictive distribution by sin(R_grid + remainder).
   The ensemble is a mixture of probabilities; it has no native logit map.
2. Design.  Five members of the released pilot protocol (MLP 2-64-64-3, Adam 1e-2, 600
   full-batch epochs) trained on the RELEASED training sample; member k uses initialization
   seed k (deep-ensemble style: only the initialization differs).  Member 0 IS the released
   pilot: TIE-IN asserted against run/pilot_results.json (as in continuum_certificate.py);
   abort on mismatch.  Test set: the released test draw.  All certificate arithmetic float64
   (trained weights cast).  L_k = prod_i ||W_i^(k)||_2.  Evaluation set: test points the
   ENSEMBLE classifies correctly at the unrotated input.  Family: rotation +-15 deg; grids
   m in {121, 1201, 12001}; dense check on 24001 nodes.
3. H1 (soundness, KILL): on the dense grid, (a) no continuum-certified point (any grid) flips,
   and (b) for every point continuum-certified at m = 1201, TV(p_bar(x), p_bar(T_theta x)) <=
   sin(R_grid + remainder) at every dense node.  Any violation -> bug; nothing enters the paper.
4. H2 (non-vacuity): predicted L_mix in [20, 2000] and ensemble continuum pass rate at
   m = 1201 >= 50% of n_eval (prediction: >= 90%).  NULL: < 10% -> reported plainly as vacuous;
   10-50% -> partial.
   Descriptive (no verdict): per-member L_k and continuum pass rates at 1201 (member 0 must
   equal continuum_certificate.json's 1201 count -- consistency check, reported); node pass
   rates; for points continuum-certified at 1201, the certified TV radius sin(R + remainder)
   (median, 90th percentile, max) and the empirical max TV on the dense grid, for the ensemble
   and for member 0 alone; looseness = certified / empirical TV (median).
5. One benchmark, one ensemble -- flagged.  CPU, minutes.
6. Output: run/ensemble_certificate.json:
   {config, tie_in, lipschitz: {per_member_L, L_mix, within_predicted_range_20_2000},
    members: {k: {cont_pass_1201, node_pass_1201, n_eval}},
    grids: {m: {dtheta_rad, n_eval, node_pass, node_pass_rate, cont_pass, cont_pass_rate,
                remainder_mean, remainder_max}},
    tv: {ensemble: {...}, member0: {...}},
    dense_check: {m_dense, n_checked, cont_certified_flipped, tv_violations},
    verdicts: {H1_soundness, H2_non_vacuity_at_1201}}
7. Honesty: the global spectral product is loose (see continuum_certificate.py); scoped to this synthetic
   benchmark; a deep-ensemble of five tiny MLPs is a demonstration of Lemma S2, not evidence
   about ensembles at scale.

Run:  python ensemble_certificate.py
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certificate_pilot as cp  # noqa: E402  (seeds 0 at import; main() is NOT called)
import continuum_certificate as cc  # noqa: E402  (main() is NOT called)

N_MEMBERS = 5
GRIDS = [121, 1201, 12001]
M_DENSE = 24001


def train_member(seed, xtr, ytr):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cp.MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        loss = F.nll_loss(torch.log(model(xtr) + 1e-12), ytr)
        loss.backward()
        opt.step()
    model.eval()
    return model


def released_training_sample():
    """The released pilot's training draw: same RNG consumption as retrain_released_pilot."""
    torch.manual_seed(0)
    np.random.seed(0)
    cp.MLP()                       # init consumes the RNG exactly as in the released run
    return cp.sample(cp.N_TRAIN)


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


def main():
    model0, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model0, x, y)
    tie_ok = {k: tie[k] == released[k] for k in tie}
    assert all(tie_ok.values()), f"member 0 does not reproduce pilot_results.json: {tie}"

    xtr, ytr = released_training_sample()
    members = [model0] + [train_member(k, xtr, ytr) for k in range(1, N_MEMBERS)]
    nets = [torch.nn.Sequential(*[m for m in mdl.net]).double() for mdl in members]
    Ls = [float(np.prod([float(torch.linalg.matrix_norm(l.weight.detach(), ord=2))
                         for l in net if isinstance(l, torch.nn.Linear)])) for net in nets]
    L_mix = math.sqrt(float(np.mean([v * v for v in Ls])))

    x64 = x.double()
    y_list = [int(t) for t in y]

    def p_member(k, xs):
        with torch.no_grad():
            return F.softmax(nets[k](xs), dim=-1)

    def p_ens(xs):
        return sum(p_member(k, xs) for k in range(N_MEMBERS)) / N_MEMBERS

    def rotate(xi, thetas):
        c, s = torch.cos(thetas), torch.sin(thetas)
        return torch.stack([c * xi[0] - s * xi[1], s * xi[0] + c * xi[1]], dim=1)

    def certify(pfun, L, idx, m):
        thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
        dtheta = 2 * cp.THETA_MAX / (m - 1)
        rows = {}
        for i in idx:
            xi = x64[i]
            p0 = pfun(xi.unsqueeze(0))[0]
            ps = pfun(rotate(xi, thetas))
            R = float(cp.d_fr(p0.unsqueeze(0), ps).max())
            delta = float(cp.boundary_delta(p0))
            r = L * float(xi.norm()) * dtheta / (4 * math.sqrt(2))
            rows[i] = (R, delta, r, dtheta)
        return rows

    pb = p_ens(x64)
    eval_idx = [i for i in range(cp.N_TEST) if int(pb[i].argmax()) == y_list[i]]

    grids_out, cont_sets, rows_1201 = {}, {}, None
    for m in GRIDS:
        rows = certify(p_ens, L_mix, eval_idx, m)
        node = [i for i, (R, d, r, _) in rows.items() if R < d]
        cont = [i for i, (R, d, r, _) in rows.items() if R + r < d]
        cont_sets[m] = set(cont)
        if m == 1201:
            rows_1201 = rows
        rems = [r for (_, _, r, _) in rows.values()]
        grids_out[str(m)] = {"dtheta_rad": 2 * cp.THETA_MAX / (m - 1), "n_eval": len(eval_idx),
                             "node_pass": len(node), "node_pass_rate": len(node) / len(eval_idx),
                             "cont_pass": len(cont), "cont_pass_rate": len(cont) / len(eval_idx),
                             "remainder_mean": float(np.mean(rems)),
                             "remainder_max": float(np.max(rems))}

    # members alone at m = 1201 (each on its own correctly classified points)
    members_out = {}
    for k in range(N_MEMBERS):
        pk = p_member(k, x64)
        idx_k = [i for i in range(cp.N_TEST) if int(pk[i].argmax()) == y_list[i]]
        rows_k = certify(lambda xs, k=k: p_member(k, xs), Ls[k], idx_k, 1201)
        members_out[str(k)] = {
            "n_eval": len(idx_k),
            "node_pass_1201": sum(R < d for (R, d, r, _) in rows_k.values()),
            "cont_pass_1201": sum(R + r < d for (R, d, r, _) in rows_k.values())}
        if k == 0:
            rows0_1201 = rows_k

    # dense check: flips (all grids' continuum sets) and TV (1201 set), ensemble and member 0
    thetas_d = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, M_DENSE, dtype=torch.float64)
    union = set().union(*cont_sets.values())
    flipped, tv_viol = [], []
    tv_rows = {"ensemble": [], "member0": []}
    for i in sorted(union | cont_sets[1201]):
        ps = p_ens(rotate(x64[i], thetas_d))
        p0 = p_ens(x64[i].unsqueeze(0))[0]
        if i in union and bool((ps.argmax(-1) != int(p0.argmax())).any()):
            flipped.append(i)
        if i in cont_sets[1201]:
            R, d, r, _ = rows_1201[i]
            cert_tv = math.sin(R + r)
            emp_tv = float(tv(p0.unsqueeze(0), ps).max())
            tv_rows["ensemble"].append((cert_tv, emp_tv))
            if emp_tv > cert_tv + 1e-12:
                tv_viol.append(i)
    for i, (R, d, r, _) in rows0_1201.items():
        if R + r < d:
            ps = p_member(0, rotate(x64[i], thetas_d))
            p0 = p_member(0, x64[i].unsqueeze(0))[0]
            cert_tv, emp_tv = math.sin(R + r), float(tv(p0.unsqueeze(0), ps).max())
            tv_rows["member0"].append((cert_tv, emp_tv))
            if emp_tv > cert_tv + 1e-12:
                tv_viol.append(("member0", i))

    def tv_summary(rows):
        c = np.array([a for a, _ in rows])
        e = np.array([b for _, b in rows])
        return {"n": len(rows), "cert_tv_median": float(np.median(c)),
                "cert_tv_p90": float(np.percentile(c, 90)), "cert_tv_max": float(c.max()),
                "emp_tv_median": float(np.median(e)), "emp_tv_max": float(e.max()),
                "looseness_median": float(np.median(c / np.maximum(e, 1e-300)))}

    r1201 = grids_out["1201"]["cont_pass_rate"]
    h2 = "PASS" if (r1201 >= 0.5 and 20 <= L_mix <= 2000) else (
        "PARTIAL" if r1201 >= 0.1 else "NULL")
    out = {
        "config": {"n_members": N_MEMBERS, "member_seeds": list(range(N_MEMBERS)),
                   "training_sample": "released pilot training draw (shared)",
                   "grids": GRIDS, "m_dense": M_DENSE,
                   "theta_max_deg": math.degrees(cp.THETA_MAX),
                   "bound": "R_grid + L_mix*||x||*dtheta/(4*sqrt(2)) < delta; "
                            "L_mix = sqrt(mean_k L_k^2), L_k = prod ||W_i||_2",
                   "spec": "registered before the run"},
        "tie_in": {"released": {k: released[k] for k in tie}, "retrain": tie, "equal": tie_ok},
        "lipschitz": {"per_member_L": Ls, "L_mix": L_mix,
                      "within_predicted_range_20_2000": 20 <= L_mix <= 2000},
        "members": members_out,
        "grids": grids_out,
        "tv": {"ensemble": tv_summary(tv_rows["ensemble"]),
               "member0": tv_summary(tv_rows["member0"])},
        "dense_check": {"m_dense": M_DENSE, "n_checked": len(union | cont_sets[1201]),
                        "cont_certified_flipped": len(flipped),
                        "tv_violations": len(tv_viol)},
        "verdicts": {"H1_soundness": "PASS" if not (flipped or tv_viol) else "KILL",
                     "H2_non_vacuity_at_1201": h2},
    }
    path = os.path.join(cp.OUT_DIR, "ensemble_certificate.json")
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists: rename it before a rerun")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("lipschitz", "members", "grids", "tv", "dense_check",
                                          "verdicts")}, indent=2))
    assert not (flipped or tv_viol), "H1 KILL: soundness violated on the dense grid"


if __name__ == "__main__":
    main()
