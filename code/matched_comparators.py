"""
Matched comparators for the distribution-level and confidence-adaptive certificates.

Registered 2026-10-03 19:40 and amended 19:46, after a novelty review, before this script ran.

1. Claims served.  (i) The vertex form, a second-order strengthening of the Le Cam route near a vertex:
   for distributions p, q and any class c, TV(p, q) <= (1 - p_c) + (1 - q_c); on the sqrt(p)
   sphere the angle of q to e_c is <= a' + d_FR(p', q), cos a' = sqrt(p'_c), for any p'.  Hence
   1 - q_c <= sin^2(min(a' + r, pi/2)) when d_FR(p', q) <= r.  On a grid with the confidence_adaptive.py per-node
   remainders r_j, c = yhat (reference argmax), a_j = angle of node j to e_yhat:
       TV-vertex = max_j min{ TV(p_x, p_j) + sin(min(r_j, pi/2)),
                              (1 - p_x,yhat) + sin^2(min(a_j + r_j, pi/2)) }    (<= TV-local).
   (ii) Matched NON-Fisher-Rao comparators.  For any class c, u = 1 - p_c and
   ||zdot|| <= L per unit input length: udot = p_c sum_{b != c} p_b (zdot_b - zdot_c), so
   |udot| <= sqrt2 L u, and the TV speed (1/2) sum_a p_a |zdot_a - zbar| <= sum_{b != c} p_b
   |zdot_b - zdot_c| <= sqrt2 L u.  Hence TV(p(0), p(s)) <= u(0) expm1(sqrt2 L s), and also
   <= L s / (2 sqrt2) (TV speed <= Fisher-Rao speed).  Per node j (half-segment input length lam_h):
       rho_j = min(u_j expm1(sqrt2 L lam_h), L lam_h / (2 sqrt2)),  u_j = 1 - max_c p_j,c;
   ensemble (TV is convex): rho_j = mean_k min(u_kj expm1(sqrt2 L_k lam_h), L_k lam_h / (2 sqrt2)).
       TV-direct-global = max_j TV(p_x, p_j) + L lam_h / (2 sqrt2)      (ensemble: L_mean)
       TV-direct-local  = max_j [ TV(p_x, p_j) + rho_j ]
       TV-combined      = max_j min{ FR-local term, vertex term, direct term }
   Argmax, adaptive probability margin: the gap to any runner-up moves by <= 2 TV, so the argmax
   is certified iff gap_j(yhat vs runner-up) > 2 rho_j at every node j.
2. Design.  Identical to confidence_adaptive.py: same retrained pilot (tie-in), same
   ensemble_certificate.py members, same evaluation sets, grids m in {121, 1201}, per-node r_j computed by the same
   code, dense check on 24001 nodes; single model and ensemble.  TV in the exact cancellation-free
   form TV = (sum_{i != c} |p_i - q_i| + |sum_{i != c} (q_i - p_i)|) / 2 (minors from
   log-probabilities); the naive form (as in confidence_adaptive.py) only for the tie-in.
3. Tie-in (gating; STOP on failure): pilot node statistics == pilot_results.json, member
   constants == confidence_adaptive.py, and the recomputed confidence_adaptive.py counts and TV-global / TV-local /
   empirical-TV summaries == confidence_adaptive.json, exactly.
4. H1 (soundness, KILL): no evaluated point with a finite certificate has dense empirical max TV
   (exact form) above TV-vertex, TV-direct-global, TV-direct-local or TV-combined (rel 1e-9, abs
   1e-15); TV-vertex <= TV-local everywhere.  H1' (KILL): no dense point is farther in exact TV
   from its nearest node than that node's rho_j (both grids, every evaluated point); no point
   certified by the adaptive probability margin flips on the dense grid.
5. Predictions.  H2 (informed): median TV-local / TV-vertex >= 100 at m = 121, both arms.
   H3 (informed): median TV-vertex / empirical TV <= 100, both grids, both arms.  H4: median
   TV-local / TV-direct-local >= 100 at m = 121, both arms.  H5: median TV-direct-local <= median
   TV-vertex, both arms, both grids.  H6: adaptive probability margin count >= FR-local count at
   m = 121, both arms.  H7 (expectation): an FR term is the active minimum of TV-combined at
   <= 10% of the points.  Descriptive: medians / p90; detection factors (max dense ratio over the
   certificate) for every check; max |exact - naive| empirical TV.
6. Output: run/matched_comparators.json (refuses to overwrite).
7. Honesty: H2/H3 were set knowing the released confidence_adaptive.py medians, so they are informed; H4-H7 follow
   from the derivation above, made before any run.  If H4-H6 hold, the article may not attribute the
   distribution-level certificate, the confidence-adaptive gain or the ensemble gain to the
   Fisher-Rao geometry.  Saturated synthetic benchmark.

Run:  python matched_comparators.py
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
import certificate_pilot as cp  # noqa: E402
import confidence_adaptive as ca  # noqa: E402
import continuum_certificate as cc  # noqa: E402
import ensemble_certificate as ec  # noqa: E402

GRIDS = ca.GRIDS
M_DENSE = ca.M_DENSE
SQ2 = ca.SQ2
HALF_PI = math.pi / 2
rotate = ca.rotate


def minor_mass(lp, c):
    """1 - p_c from log-probabilities, without cancellation (rows or a single vector)."""
    return torch.cat([lp[..., :c], lp[..., c + 1:]], -1).exp().sum(-1)


def top_minor_mass(lp):
    """1 - max_c p_c per row, without cancellation."""
    c = lp.argmax(-1, keepdim=True)
    masked = lp.scatter(-1, c, float("-inf"))
    return torch.logsumexp(masked, -1).exp()


def tv_exact(lp_ref, lp, c):
    """TV between lp_ref and each row of lp (broadcast), cancellation-free, any class c."""
    pm = torch.cat([lp_ref[..., :c], lp_ref[..., c + 1:]], -1).exp()
    qm = torch.cat([lp[..., :c], lp[..., c + 1:]], -1).exp()
    return 0.5 * ((pm - qm).abs().sum(-1) + (qm.sum(-1) - pm.sum(-1)).abs())


def tv_rows(lp1, lp2):
    """Row-wise exact TV between two stacks of log-probabilities (class = argmax of lp1 rows)."""
    c = lp1.argmax(-1, keepdim=True)
    mask = torch.ones_like(lp1, dtype=torch.bool).scatter(-1, c, False)
    pm, qm = lp1.exp() * mask, lp2.exp() * mask
    return 0.5 * ((pm - qm).abs().sum(-1) + (qm.sum(-1) - pm.sum(-1)).abs())


def summ(v):
    return {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))}


def main():
    model0, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model0, x, y)
    assert all(tie[k] == released[k] for k in tie), "retrain does not reproduce the pilot"
    rel_k = json.load(open(os.path.join(cp.OUT_DIR, "confidence_adaptive.json")))
    xtr, ytr = ec.released_training_sample()
    members = [model0] + [ec.train_member(k, xtr, ytr) for k in range(1, ec.N_MEMBERS)]
    nets = [torch.nn.Sequential(*[m for m in mdl.net]).double() for mdl in members]
    Ls = [float(np.prod([float(torch.linalg.matrix_norm(l.weight.detach(), ord=2))
                         for l in net if isinstance(l, torch.nn.Linear)])) for net in nets]
    assert Ls == rel_k["config"]["lipschitz"]["per_member_L"], "member constants differ from confidence_adaptive.py"
    L_mix = math.sqrt(float(np.mean([v * v for v in Ls])))
    L_mean = float(np.mean(Ls))
    x64 = x.double()
    y_list = [int(t) for t in y]

    def lp_member(k, xs):
        with torch.no_grad():
            return F.log_softmax(nets[k](xs), dim=-1)

    def lp_ens(xs):
        lps = torch.stack([lp_member(k, xs) for k in range(ec.N_MEMBERS)])
        return torch.logsumexp(lps, 0) - math.log(ec.N_MEMBERS)

    results = {"single": {}, "ensemble": {}}
    tie_in = {}
    viol = {"tv_vertex": 0, "tv_direct_global": 0, "tv_direct_local": 0, "tv_combined": 0,
            "vertex_gt_local": 0, "rho_remainder": 0, "adaptive_margin_flip": 0}
    detect = {"tv_vertex": 0.0, "tv_direct_local": 0.0, "rho_remainder": 0.0}
    thetas_d = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, M_DENSE, dtype=torch.float64)
    max_naive_exact = 0.0

    for arm_name, lpf, is_ens in (("single", lambda xs: lp_member(0, xs), False),
                                  ("ensemble", lp_ens, True)):
        lpb = lpf(x64)
        eval_idx = [i for i in range(cp.N_TEST) if int(lpb[i].argmax()) == y_list[i]]
        for m in GRIDS:
            # ---- the confidence_adaptive.main loop, verbatim, plus the new terms ----
            thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
            dth = 2 * cp.THETA_MAX / (m - 1)
            cnt = {"node": 0, "fr_global": 0, "fr_local": 0, "margin": 0}
            tv_glob, tv_loc, emp_tv, loose = [], [], [], []
            t_vert, t_dg, t_dl, t_comb = [], [], [], []
            emp_exact, gain_v, gain_d, loose_v, loose_d = [], [], [], [], []
            fr_active, comb_lt_direct, vertex_active, adapt_cnt = 0, 0, 0, 0
            per_point = {}
            for i in eval_idx:
                xi = x64[i]
                lam_h = float(xi.norm()) * dth / 2
                lp0 = lpf(xi.unsqueeze(0))[0]
                p0 = lp0.exp()
                yhat = int(p0.argmax())
                lpn = lpf(rotate(xi, thetas))
                pn = lpn.exp()
                R = float(ca.chord_angle(lp0.expand_as(lpn), lpn, yhat).max())
                delta = float(cp.boundary_delta(p0))
                Lg = L_mix if is_ens else Ls[0]
                r_glob = Lg * lam_h / (2 * SQ2)
                lpk_all = [lp_member(k, rotate(xi, thetas)) for k in range(ec.N_MEMBERS)] if is_ens else None
                r_nodes = []
                for j in range(m):
                    c = int(pn[j].argmax())
                    if not is_ens:
                        r = min(ca.f_local(ca.angle_to_vertex(lpn[j], c), lam_h, Ls[0]), r_glob)
                    else:
                        C2 = []
                        for k in range(ec.N_MEMBERS):
                            ak = ca.angle_to_vertex(lpk_all[k][j], c)
                            fk = ca.f_local(ak, lam_h, Ls[k])
                            amax = min(ak + fk, math.pi / 2) if math.isfinite(fk) else math.pi / 2
                            C2.append((math.sin(amax) * Ls[k] / SQ2) ** 2)
                        r = min(math.sqrt(float(np.mean(C2))) * lam_h, r_glob)
                    r_nodes.append(r)
                r_loc = max(r_nodes)
                node_tv = float(ca.tv(p0.unsqueeze(0), pn).max())
                cnt["node"] += int(R < delta)
                cnt["fr_global"] += int(R + r_glob < delta)
                cnt["fr_local"] += int(R + r_loc < delta)
                if not is_ens:
                    with torch.no_grad():
                        z = nets[0](rotate(xi, thetas))
                    zy = z[:, yhat]
                    zo = torch.cat([z[:, :yhat], z[:, yhat + 1:]], 1).max(1).values
                    mcert = float((zy - zo).min()) > SQ2 * Ls[0] * lam_h
                else:
                    py = pn[:, yhat]
                    po = torch.cat([pn[:, :yhat], pn[:, yhat + 1:]], 1).max(1).values
                    mcert = float((py - po).min()) > (L_mean / SQ2) * lam_h
                cnt["margin"] += int(mcert)
                tg = node_tv + math.sin(min(r_glob, math.pi / 2))
                tl = node_tv + math.sin(min(r_loc, math.pi / 2))
                tv_glob.append(tg)
                tv_loc.append(tl)
                # ---- new: vertex form (Fisher-Rao) ----
                rest_x = float(minor_mass(lp0, yhat))
                tvj = tv_exact(lp0.expand_as(lpn), lpn, yhat)          # exact node TVs
                a_j = torch.arcsin(minor_mass(lpn, yhat).clamp(max=1.0).sqrt())
                rj = torch.tensor(r_nodes, dtype=torch.float64)
                fr_term = tvj + torch.sin(rj.clamp(max=HALF_PI))
                vx_term = rest_x + torch.sin((a_j + rj).clamp(max=HALF_PI)) ** 2
                tj = torch.minimum(fr_term, vx_term)
                jv = int(tj.argmax())
                tvv = float(tj[jv])
                vertex_active += int(bool(vx_term[jv] < fr_term[jv]))
                if tvv > tl * (1 + 1e-9) + 1e-15:
                    viol["vertex_gt_local"] += 1
                # ---- new: direct probability-space comparators (no Fisher-Rao geometry) ----
                if not is_ens:
                    u = top_minor_mass(lpn)
                    rho = torch.minimum(u * math.expm1(SQ2 * Ls[0] * lam_h),
                                        torch.full_like(u, Ls[0] * lam_h / (2 * SQ2)))
                    dg_rem = Ls[0] * lam_h / (2 * SQ2)
                else:
                    rho = torch.zeros(m, dtype=torch.float64)
                    for k in range(ec.N_MEMBERS):
                        uk = top_minor_mass(lpk_all[k])
                        rho += torch.minimum(uk * math.expm1(SQ2 * Ls[k] * lam_h),
                                             torch.full_like(uk, Ls[k] * lam_h / (2 * SQ2)))
                    rho /= ec.N_MEMBERS
                    dg_rem = L_mean * lam_h / (2 * SQ2)
                d_term = tvj + rho
                tdg = float(tvj.max()) + dg_rem
                tdl = float(d_term.max())
                comb = torch.minimum(tj, d_term)
                jc = int(comb.argmax())
                tcomb = float(comb[jc])
                fr_active += int(bool(tj[jc] < d_term[jc]))
                comb_lt_direct += int(tcomb < tdl * (1 - 1e-12))
                # argmax: adaptive probability margin (gap to the runner-up moves by <= 2 TV)
                top2 = pn.topk(2, dim=-1)
                gap_ok = bool((top2.indices[:, 0] == yhat).all()) and \
                    bool(((top2.values[:, 0] - top2.values[:, 1]) > 2 * rho).all())
                adapt_cnt += int(gap_ok)
                t_vert.append(tvv)
                t_dg.append(tdg)
                t_dl.append(tdl)
                t_comb.append(tcomb)
                gain_v.append(tl / max(tvv, 1e-300))
                gain_d.append(tl / max(tdl, 1e-300))
                per_point[i] = (tl, tg, tvv, tdg, tdl, tcomb, rho, gap_ok)
            # ---- dense check ----
            step = (M_DENSE - 1) // (m - 1)
            node_of = torch.round(torch.arange(M_DENSE) / step).long()
            for i, (tl, tg, tvv, tdg, tdl, tcomb, rho, gap_ok) in per_point.items():
                xi = x64[i]
                lpd = lpf(rotate(xi, thetas_d))
                pd = lpd.exp()
                lp0 = lpf(xi.unsqueeze(0))[0]
                p0 = lp0.exp()
                yhat = int(p0.argmax())
                e_tv = float(ca.tv(p0.unsqueeze(0), pd).max())
                emp_tv.append(e_tv)
                loose.append(tl / max(e_tv, 1e-300))
                e_ex = float(tv_exact(lp0.expand_as(lpd), lpd, yhat).max())
                max_naive_exact = max(max_naive_exact, abs(e_ex - e_tv))
                emp_exact.append(e_ex)
                loose_v.append(tvv / max(e_ex, 1e-300))
                loose_d.append(tdl / max(e_ex, 1e-300))
                for key, cert in (("tv_vertex", tvv), ("tv_direct_global", tdg),
                                  ("tv_direct_local", tdl), ("tv_combined", tcomb)):
                    if math.isfinite(cert) and e_ex > cert * (1 + 1e-9) + 1e-15:
                        viol[key] += 1
                if tvv > 0:
                    detect["tv_vertex"] = max(detect["tv_vertex"], e_ex / tvv)
                if tdl > 0:
                    detect["tv_direct_local"] = max(detect["tv_direct_local"], e_ex / tdl)
                # rho_j remainder: exact TV of every dense point to its nearest node
                lpn_all = lpf(rotate(xi, torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m,
                                                        dtype=torch.float64)))
                d_node = tv_rows(lpn_all[node_of], lpd)
                rho_d = rho[node_of]
                viol["rho_remainder"] += int((d_node > rho_d * (1 + 1e-9) + 1e-15).sum())
                pos = rho_d > 0
                if bool(pos.any()):
                    detect["rho_remainder"] = max(detect["rho_remainder"],
                                                  float((d_node[pos] / rho_d[pos]).max()))
                if gap_ok and bool((pd.argmax(-1) != yhat).any()):
                    viol["adaptive_margin_flip"] += 1
            n = len(eval_idx)
            recomputed = {
                "n_eval": n, "dtheta_rad": dth, "counts": cnt,
                "tv_global": {"median": float(np.median(tv_glob)), "p90": float(np.percentile(tv_glob, 90))},
                "tv_local": {"median": float(np.median(tv_loc)), "p90": float(np.percentile(tv_loc, 90)),
                             "max": float(np.max(tv_loc))},
                "emp_tv": {"median": float(np.median(emp_tv)), "max": float(np.max(emp_tv))},
                "looseness_local_median": float(np.median(loose))}
            ok = recomputed == rel_k["results"][arm_name][str(m)]
            tie_in[f"{arm_name}_{m}"] = ok
            assert ok, f"tie-in to confidence_adaptive.json failed at {arm_name} m={m}: {recomputed}"
            results[arm_name][str(m)] = {
                "n_eval": n,
                "counts": dict(cnt, adaptive_prob_margin=adapt_cnt),
                "tv_global": summ(tv_glob), "tv_local": summ(tv_loc),
                "tv_vertex": summ(t_vert), "tv_direct_global": summ(t_dg),
                "tv_direct_local": summ(t_dl), "tv_combined": summ(t_comb),
                "emp_tv_exact": {"median": float(np.median(emp_exact)), "max": float(np.max(emp_exact))},
                "gain_local_over_vertex_median": float(np.median(gain_v)),
                "gain_local_over_direct_median": float(np.median(gain_d)),
                "looseness_vertex": {"median": float(np.median(loose_v)), "p90": float(np.percentile(loose_v, 90))},
                "looseness_direct_local": {"median": float(np.median(loose_d)),
                                           "p90": float(np.percentile(loose_d, 90))},
                "looseness_local_median": recomputed["looseness_local_median"],
                "vertex_term_active_share": vertex_active / n,
                "fr_term_active_in_combined_share": fr_active / n,
                "combined_strictly_below_direct_share": comb_lt_direct / n}
            print(arm_name, m, json.dumps(results[arm_name][str(m)]), flush=True)

    r = results
    verdicts = {
        "H1_soundness": "PASS" if not any(viol.values()) else "KILL",
        "H2_vertex_gain_ge_100_at_121": {a: r[a]["121"]["gain_local_over_vertex_median"] >= 100 for a in r},
        "H3_vertex_looseness_le_100": {f"{a}_{m}": r[a][str(m)]["looseness_vertex"]["median"] <= 100
                                       for a in r for m in GRIDS},
        "H4_direct_gain_ge_100_at_121": {a: r[a]["121"]["gain_local_over_direct_median"] >= 100 for a in r},
        "H5_direct_median_le_vertex_median": {f"{a}_{m}": r[a][str(m)]["tv_direct_local"]["median"]
                                              <= r[a][str(m)]["tv_vertex"]["median"]
                                              for a in r for m in GRIDS},
        "H6_adaptive_margin_ge_fr_local_at_121": {a: r[a]["121"]["counts"]["adaptive_prob_margin"]
                                                  >= r[a]["121"]["counts"]["fr_local"] for a in r},
        "H7_fr_active_in_combined_le_10pct": {f"{a}_{m}": r[a][str(m)]["fr_term_active_in_combined_share"] <= 0.10
                                              for a in r for m in GRIDS}}
    out = {"config": {"grids": GRIDS, "m_dense": M_DENSE, "n_members": ec.N_MEMBERS,
                      "lipschitz": {"per_member_L": Ls, "L_mix": L_mix, "L_mean": L_mean},
                      "spec": "registered 2026-10-03 19:40, amended 19:46, before the run"},
           "tie_in_confidence_adaptive": tie_in,
           "results": results, "violations": viol, "detection_factors_max_ratio": detect,
           "max_abs_exact_minus_naive_emp_tv": max_naive_exact,
           "verdicts": verdicts}
    path = os.path.join(cp.OUT_DIR, "matched_comparators.json")
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists: rename it before a rerun")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"violations": viol, "detect": detect, "verdicts": verdicts,
                      "max_abs_exact_minus_naive_emp_tv": max_naive_exact}, indent=2))
    assert not any(viol.values()), "H1 KILL"


if __name__ == "__main__":
    main()
