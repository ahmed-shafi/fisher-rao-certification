"""
Confidence-adaptive remainder: argmax and distribution-level continuum certificates.

Registered before this script ran.

1. Claim served.  Lemma 2(i) of the article (confidence-adaptive remainder).  For f = softmax o z with ||J_z|| <= L along an input
   path, and any class c, the Fisher-Rao speed satisfies
       speed <= sqrt(lambda_max(S)) ||J_z gdot|| / 2 <= sin(a(t)) L ||gdot|| / sqrt(2),
   where cos a(t) = sqrt(p_c(t)) (lambda_max(S) <= 2(1 - p_top) <= 2 sin^2 a by Gershgorin).
   Since a(t) <= a(0) + l(t) (l = Fisher-Rao arc length), comparison with dl/ds = sin(a0 + l) L/sqrt2
   (s = input arc length) gives, while a0 + l <= pi/2,
       l(s) <= 2 atan( tan(a0/2) exp(L s / sqrt 2) ) - a0  =: f(a0, s),
   and l(s) <= L s / (2 sqrt 2) always (global remainder).  On a grid, every point of a segment is within
   input length lam_h = ||x|| dtheta / 2 of a node, so each half-segment from node j has
   Fisher-Rao length <= r_j = min(f(a_j, lam_h), global) (f used only if a_j + f <= pi/2), with
   a_j = arcsin sqrt(1 - p_c(node j)), c the node's argmax.  Certificates:
     argmax:   R_grid + max_j r_j < delta(p_x);
     TV:       TV(p_x, p(t)) <= max_j TV(p_x, p_j) + sin(max_j r_j)   (TV triangle inequality and
               Le Cam's TV <= sin d_FR between a point and its nearer node), for every t.
   For a mixture p_bar = mean_k p_k (Supplementary Lemma S2), on a half-segment from node j each member's speed
   is <= C_kj ||gdot|| with C_kj = sin(min(a_kj + f(a_kj, lam_h; L_k), pi/2)) L_k / sqrt 2 (a_kj from
   member k's own p_k,c at the node, c = the ensemble's node argmax), so the mixture's half-segment
   length is <= sqrt(mean_k C_kj^2) lam_h (also capped by the global L_mix remainder).
2. Design.  The released pilot (tie-in as in continuum_certificate.py) and the ensemble_certificate.py ensemble
   (members as in ensemble_certificate.py).  Evaluation sets as there.  Grids m in {121, 1201};
   dense check on 24001 nodes.  Arms (single model): FR-global (global remainder), FR-local (new), logit
   margin (control, constant sqrt(2) L); TV-global (max_j TV_j + sin(global remainder)), TV-local
   (new).  Arms (ensemble): FR-global (L_mix), FR-local (mixture bound above), probability margin
   (control: p_bar_yhat - p_bar_k is (mean_k L_k / sqrt 2)-Lipschitz, since ||S v|| <= ||v||/2);
   TV-global and TV-local as above.
3. H1 (soundness, KILL): on the dense grid, (a) no point certified by any arm flips; (b) for every
   point certified by FR-local at m = 121, the Fisher-Rao distance of every dense point to its
   nearest grid node is <= that node's local remainder r_j; (c) empirical max TV <= the TV-local certificate
   (and <= TV-global) for every evaluated point with a finite certificate.  Any violation -> bug.
4. H2 (argmax): at m = 121, FR-local certifies >= the FR-global count, and (prediction) equals the
   node-certificate count (584 single model), hence >= the logit-margin count (582).  FALSIFIED if
   FR-local < node count at m = 121; reported as measured.
5. H3 (distribution level): median TV-local certified radius over the evaluated points at m = 121
   <= 1e-4 for the single model (prediction) and <= 1e-3 for the ensemble.  FALSIFIED otherwise.
   Descriptive: TV-global vs TV-local medians/p90 at both grids; median looseness (certified /
   empirical TV); probability-margin vs FR-local counts for the ensemble.
6. Output: run/confidence_adaptive.json.
7. Honesty: synthetic, saturated benchmark (most outputs within 1e-6 of a vertex), where a
   confidence-adaptive bound is expected to help most; scoped accordingly.

Run:  python confidence_adaptive.py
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
import continuum_certificate as cc  # noqa: E402
import ensemble_certificate as ec  # noqa: E402

GRIDS = [121, 1201]
M_DENSE = 24001
SQ2 = math.sqrt(2.0)


def f_local(a, s, L):
    """Fisher-Rao length bound from a node at angle a to the vertex, input length s."""
    v = 2 * math.atan(math.tan(a / 2) * math.exp(L * s / SQ2)) - a
    return v if a + v <= math.pi / 2 else math.inf


def angle_to_vertex(lp, c):
    rest = float(torch.cat([lp[:c], lp[c + 1:]]).exp().sum())
    return math.asin(math.sqrt(min(rest, 1.0)))


def chord_angle(lp1, lp2, c):
    """Accurate spherical angle between sqrt(p1) and sqrt(p2) (rows: log-probabilities)."""
    sq1, sq2 = (0.5 * lp1).exp(), (0.5 * lp2).exp()
    minor = torch.ones(lp1.shape[-1], dtype=torch.bool)
    minor[c] = False
    r1, r2 = lp1[..., minor].exp().sum(-1), lp2[..., minor].exp().sum(-1)
    d = ((sq1[..., minor] - sq2[..., minor]) ** 2).sum(-1) + \
        ((r2 - r1) / (sq1[..., c] + sq2[..., c])) ** 2
    return 2 * torch.arcsin((d.sqrt() / 2).clamp(max=1.0))


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


def rotate(xi, thetas):
    c, s = torch.cos(thetas), torch.sin(thetas)
    return torch.stack([c * xi[0] - s * xi[1], s * xi[0] + c * xi[1]], dim=1)


def main():
    model0, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model0, x, y)
    assert all(tie[k] == released[k] for k in tie), "retrain does not reproduce the pilot"
    xtr, ytr = ec.released_training_sample()
    members = [model0] + [ec.train_member(k, xtr, ytr) for k in range(1, ec.N_MEMBERS)]
    nets = [torch.nn.Sequential(*[m for m in mdl.net]).double() for mdl in members]
    Ls = [float(np.prod([float(torch.linalg.matrix_norm(l.weight.detach(), ord=2))
                         for l in net if isinstance(l, torch.nn.Linear)])) for net in nets]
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
    dense_viol = {"flip": 0, "remainder": 0, "tv": 0}
    thetas_d = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, M_DENSE, dtype=torch.float64)

    for arm_name, lpf, is_ens in (("single", lambda xs: lp_member(0, xs), False),
                                  ("ensemble", lp_ens, True)):
        lpb = lpf(x64)
        eval_idx = [i for i in range(cp.N_TEST) if int(lpb[i].argmax()) == y_list[i]]
        for m in GRIDS:
            thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
            dth = 2 * cp.THETA_MAX / (m - 1)
            cnt = {"node": 0, "fr_global": 0, "fr_local": 0, "margin": 0}
            tv_glob, tv_loc, emp_tv, loose = [], [], [], []
            per_point = {}
            for i in eval_idx:
                xi = x64[i]
                lam_h = float(xi.norm()) * dth / 2
                lp0 = lpf(xi.unsqueeze(0))[0]
                p0 = lp0.exp()
                yhat = int(p0.argmax())
                lpn = lpf(rotate(xi, thetas))
                pn = lpn.exp()
                R = float(chord_angle(lp0.expand_as(lpn), lpn, yhat).max())
                delta = float(cp.boundary_delta(p0))
                Lg = L_mix if is_ens else Ls[0]
                r_glob = Lg * lam_h / (2 * SQ2)
                # local remainder per node (both half-segments use the node's own state)
                lpk_all = [lp_member(k, rotate(xi, thetas)) for k in range(ec.N_MEMBERS)] if is_ens else None
                r_nodes = []
                for j in range(m):
                    c = int(pn[j].argmax())
                    if not is_ens:
                        r = min(f_local(angle_to_vertex(lpn[j], c), lam_h, Ls[0]), r_glob)
                    else:
                        C2 = []
                        for k in range(ec.N_MEMBERS):
                            ak = angle_to_vertex(lpk_all[k][j], c)
                            fk = f_local(ak, lam_h, Ls[k])
                            amax = min(ak + fk, math.pi / 2) if math.isfinite(fk) else math.pi / 2
                            C2.append((math.sin(amax) * Ls[k] / SQ2) ** 2)
                        r = min(math.sqrt(float(np.mean(C2))) * lam_h, r_glob)
                    r_nodes.append(r)
                r_loc = max(r_nodes)
                node_tv = float(tv(p0.unsqueeze(0), pn).max())
                cnt["node"] += int(R < delta)
                cnt["fr_global"] += int(R + r_glob < delta)
                cnt["fr_local"] += int(R + r_loc < delta)
                # control: logit margin (single) or probability margin (ensemble)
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
                per_point[i] = (R, delta, r_loc, r_nodes, tl, tg, mcert)
            # dense soundness check (once, at m = 121 for the remainder; flips and TV at both)
            for i, (R, delta, r_loc, r_nodes, tl, tg, mcert) in per_point.items():
                xi = x64[i]
                lpd = lpf(rotate(xi, thetas_d))
                pd = lpd.exp()
                lp0 = lpf(xi.unsqueeze(0))[0]
                p0 = lp0.exp()
                yhat = int(p0.argmax())
                e_tv = float(tv(p0.unsqueeze(0), pd).max())
                emp_tv.append(e_tv)
                loose.append(tl / max(e_tv, 1e-300))
                if e_tv > tl * (1 + 1e-9) + 1e-15 or e_tv > tg * (1 + 1e-9) + 1e-15:
                    dense_viol["tv"] += 1
                certified_any = (R + r_loc < delta)
                if (certified_any or mcert) and bool((pd.argmax(-1) != yhat).any()):
                    dense_viol["flip"] += 1
                if m == 121 and certified_any:
                    # nearest grid node of every dense point, FR distance to it vs r_j
                    step = (M_DENSE - 1) // (m - 1)
                    node_of = torch.round(torch.arange(M_DENSE) / step).long()
                    lpn_all = lpf(rotate(xi, torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m,
                                                            dtype=torch.float64)))
                    for c in set(int(v) for v in pd.argmax(-1)):
                        sel = pd.argmax(-1) == c
                        d = chord_angle(lpd[sel], lpn_all[node_of[sel]], c)
                        rj = torch.tensor([r_nodes[int(n)] for n in node_of[sel]], dtype=torch.float64)
                        dense_viol["remainder"] += int((d > rj * (1 + 1e-9) + 1e-15).sum())
            n = len(eval_idx)
            results[arm_name][str(m)] = {
                "n_eval": n, "dtheta_rad": dth, "counts": cnt,
                "tv_global": {"median": float(np.median(tv_glob)), "p90": float(np.percentile(tv_glob, 90))},
                "tv_local": {"median": float(np.median(tv_loc)), "p90": float(np.percentile(tv_loc, 90)),
                             "max": float(np.max(tv_loc))},
                "emp_tv": {"median": float(np.median(emp_tv)), "max": float(np.max(emp_tv))},
                "looseness_local_median": float(np.median(loose))}
            print(arm_name, m, json.dumps(results[arm_name][str(m)]), flush=True)

    s121 = results["single"]["121"]["counts"]
    h2 = s121["fr_local"] >= s121["fr_global"] and s121["fr_local"] == s121["node"]
    h3s = results["single"]["121"]["tv_local"]["median"] <= 1e-4
    h3e = results["ensemble"]["121"]["tv_local"]["median"] <= 1e-3
    out = {"config": {"grids": GRIDS, "m_dense": M_DENSE, "n_members": ec.N_MEMBERS,
                      "lipschitz": {"per_member_L": Ls, "L_mix": L_mix, "L_mean": L_mean},
                      "spec": "registered before the run"},
           "results": results, "dense_violations": dense_viol,
           "verdicts": {"H1_soundness": "PASS" if not any(dense_viol.values()) else "KILL",
                        "H2_argmax_local_equals_node_at_121": bool(h2),
                        "H3_tv_local_single_median_le_1e-4": bool(h3s),
                        "H3_tv_local_ensemble_median_le_1e-3": bool(h3e)}}
    path = os.path.join(cp.OUT_DIR, "confidence_adaptive.json")
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists: rename it before a rerun")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"dense_violations": dense_viol, "verdicts": out["verdicts"]}, indent=2))
    assert not any(dense_viol.values()), "H1 KILL"


if __name__ == "__main__":
    main()
