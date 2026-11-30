"""
Theorem 3 of the article (the exact position-aware conversion) as a certificate row on the synthetic benchmark.

Registered 2026-11-21 19:26 +06, before this script was written.
Resumable: one unit per (arm, grid) cell, checkpointed atomically with
run_provenance.ArmCheckpoint; a rerun resumes; --smoke uses separate file names.

1. Claim served.  Theorem 3(i): for p, p0 in the simplex and r >= 0,
       sup_{q : d_FR(p0, q) <= r} TV(p, q) = max over NONEMPTY PROPER events A of
                                             [ sin^2(min{arcsin sqrt p0(A) + r, pi/2}) - p(A) ].
   With the confidence_adaptive.py per-node Fisher-Rao remainder r_j (computed verbatim as in comparators_ext.run_cell), every output
   on node j's half-segments lies in B(p_j, r_j); TC_j (p = p_x, p0 = p_j, r = r_j) therefore bounds TV(p_x, q) there,
   and it is the exact supremum over that ball.  Certificates: tv_tc = max_j TC_j; tv_tc_all = max_j min(gf_j, TC_j)
   with gf_j the comparators_ext.py geometry-free node term; tv_tc_glob = max_j TC_j with the global remainder L lam/(2 sqrt2).
   Numerics, cancellation-free (sin^2 a - sin^2 b = sin(a + b) sin(a - b)): with s0 = p0(A), m0 = p0(A^c),
       s0 <= 1/2:  theta = arcsin sqrt s0;  term = sin r sin(2 theta + r) + (p0(A) - p(A))  if theta + r <= pi/2,
                   else p(A^c);
       s0 >  1/2:  theta' = arcsin sqrt m0;  term = (p(A^c) - m0) + sin r sin(2 theta' - r)  if theta' >= r,
                   else p(A^c);
   event masses from log-probabilities (logsumexp); p0(A) - p(A) is formed on the side whose masses are <= 1/2.
   A self-test against the naive formula runs at start-up.
2. Design.  Identical to comparators_ext.py: the retrained pilot (tie-in), the ensemble_certificate.py members, the same evaluation sets, grids
   {121, 1201}, dense grid 24001, arms single and ensemble.
3. Tie-in (gating; STOP): counts node, fr_global, fr_local, margin, adaptive_prob_margin == matched_comparators.json;
   tv_gf summary and looseness_gf == comparators_ext.json, per cell, exactly.
4. H1 (KILL): no evaluated point has dense empirical max TV (exact form) above tv_tc, tv_tc_all or tv_tc_glob
   (rel 1e-9, abs 1e-15).  H1' (KILL): at every node TV(p_x, p_j) <= TC_j (1 + 1e-12) and
   TC_j <= min(fr_term_j, vx_term_j) (1 + 1e-12) + 1e-18 (matched_comparators.py Le Cam and vertex node terms).
5. H2: single model, both grids: median looseness(tv_tc) <= median looseness(max_j fr_term_j) / 100.
   H3 (expectation; may fail at second order): single model, both grids: median looseness(tv_tc) <= median
   looseness_gf.  Descriptive: ensemble arm; per-point tv_tc / tv_gf; looseness of tv_tc_all, tv_tc_glob; share of
   points where TC is the strict minimum at the argmax node of tv_tc_all.
6. Output run/exact_conversion.json (refuses to overwrite; smoke: exact_conversion.smoke.json).
7. Honesty.  Saturated synthetic benchmark; H3 is an open comparison, reported whatever it shows; H2 is informed.

Run:  python exact_conversion.py [--smoke] [--force-restart]
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import certificate_pilot as cp  # noqa: E402
import confidence_adaptive as ca  # noqa: E402
import continuum_certificate as cc  # noqa: E402
import ensemble_certificate as ec  # noqa: E402
import matched_comparators as mcm  # noqa: E402
import comparators_ext as cx  # noqa: E402
import run_provenance as RP  # noqa: E402

SQ2 = math.sqrt(2.0)
HALF_PI = math.pi / 2


# ---------------------------------------------------------------- Theorem 3(i)
def events(K):
    """Nonempty proper events as (index list, complement index list)."""
    out = []
    for size in range(1, K):
        for a in itertools.combinations(range(K), size):
            out.append((list(a), [k for k in range(K) if k not in a]))
    return out


def tc_terms(lp_ref, lp_nodes, r):
    """TC_j = max_A [sin^2(min(arcsin sqrt p_j(A) + r_j, pi/2)) - p_x(A)] for every node j (cancellation-free).

    lp_ref: (K,) log-probabilities of p (= p_x); lp_nodes: (m, K) log-probabilities of the centres p_j;
    r: (m,) radii.  Returns (m,) float64."""
    m, K = lp_nodes.shape
    r = r.to(torch.float64)
    sr = torch.sin(r)
    best = torch.zeros(m, dtype=torch.float64)
    for a, c in events(K):
        s0 = torch.logsumexp(lp_nodes[:, a], -1).exp()
        m0 = torch.logsumexp(lp_nodes[:, c], -1).exp()
        sx = torch.logsumexp(lp_ref[a], -1).exp()
        mx = torch.logsumexp(lp_ref[c], -1).exp()
        diff = torch.where((s0 <= 0.5) & (sx <= 0.5), s0 - sx, mx - m0)        # p0(A) - p(A)
        th = torch.arcsin(s0.clamp(max=1.0).sqrt())
        t_low = torch.where(th + r <= HALF_PI, sr * torch.sin(2 * th + r) + diff, mx.expand_as(th))
        thc = torch.arcsin(m0.clamp(max=1.0).sqrt())
        t_high = torch.where(thc >= r, (mx - m0) + sr * torch.sin(2 * thc - r), mx.expand_as(thc))
        best = torch.maximum(best, torch.where(s0 <= 0.5, t_low, t_high))
    return best


def tc_naive(p_ref, p_node, r):
    """Direct transcription of the formula, for the self-test only (moderate masses, no cancellation)."""
    K = len(p_ref)
    best = 0.0
    for a, _ in events(K):
        s0 = float(sum(p_node[i] for i in a))
        best = max(best, math.sin(min(math.asin(math.sqrt(min(s0, 1.0))) + r, HALF_PI)) ** 2 - float(sum(p_ref[i] for i in a)))
    return best


def self_test(n=2000, seed=12345):
    """tc_terms == naive formula on random moderate-mass cases (rel 1e-11), K = 2..5."""
    g = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        K = int(g.integers(2, 6))
        p = g.dirichlet(np.ones(K) * g.uniform(0.3, 3.0))
        p0 = g.dirichlet(np.ones(K) * g.uniform(0.3, 3.0))
        r = float(g.uniform(0.0, 1.6))
        fast = float(tc_terms(torch.tensor(np.log(p)), torch.tensor(np.log(p0)).unsqueeze(0),
                              torch.tensor([r], dtype=torch.float64))[0])
        slow = tc_naive(p, p0, r)
        worst = max(worst, abs(fast - slow) / max(abs(slow), 1e-12))
    assert worst < 1e-11, f"tc_terms self-test failed: max rel deviation {worst:.3e}"
    return worst


def self_test_vertex(n=400, seed=54321):
    """Near-vertex regime (minor masses 1e-9..1e-2, radii 1e-7..1e-1), where the naive formula cancels:
    tc_terms against 50-digit mpmath evaluation of the formula from the same float64 inputs (rel 1e-10)."""
    from mpmath import mp, mpf, asin as masin, sin as msin, sqrt as msqrt, pi as mpi
    mp.dps = 50
    g = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        K = int(g.integers(2, 6))
        lp0 = np.full(K, 0.0)
        lp = np.full(K, 0.0)
        top0, top = int(g.integers(K)), int(g.integers(K))
        for vec, top_k in ((lp0, top0), (lp, top)):
            minor = 10.0 ** g.uniform(-9, -2, K)
            minor[top_k] = 0.0
            vec[:] = np.log(np.where(np.arange(K) == top_k, 1.0, minor))
            vec -= np.logaddexp.reduce(vec)
        r = float(10.0 ** g.uniform(-7, -1))
        fast = float(tc_terms(torch.tensor(lp), torch.tensor(lp0).unsqueeze(0),
                              torch.tensor([r], dtype=torch.float64))[0])
        P0 = [mp.e ** mpf(float(v)) for v in lp0]
        P = [mp.e ** mpf(float(v)) for v in lp]
        z0, z = sum(P0), sum(P)
        best = mpf(0)
        for a, _ in events(K):
            s0 = sum(P0[i] for i in a) / z0
            best = max(best, msin(min(masin(msqrt(s0)) + mpf(r), mpi / 2)) ** 2 - sum(P[i] for i in a) / z)
        worst = max(worst, abs(fast - float(best)) / max(abs(float(best)), 1e-300))
    assert worst < 1e-10, f"tc_terms near-vertex self-test failed: max rel deviation {worst:.3e}"
    return worst


# ---------------------------------------------------------------- one (arm, grid) cell
def run_cell(arm_name, m, ctx):
    lpf, is_ens, nets, Ls, L_mix, L_mean, x64, eval_idx, thetas_d = (
        ctx["lpf"][arm_name], arm_name == "ensemble", ctx["nets"], ctx["Ls"], ctx["L_mix"], ctx["L_mean"],
        ctx["x64"], ctx["eval_idx"][arm_name], ctx["thetas_d"])
    thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
    dth = 2 * cp.THETA_MAX / (m - 1)

    def lp_member(k, xs):
        with torch.no_grad():
            return F.log_softmax(nets[k](xs), dim=-1)

    cnt = {"node": 0, "fr_global": 0, "fr_local": 0, "margin": 0, "adaptive_prob_margin": 0}
    t_gf, t_tc, t_tca, t_tcg, t_fr, emp = [], [], [], [], [], []
    loose_gf = []
    viol = {"tv_tc": 0, "tv_tc_all": 0, "tv_tc_glob": 0}
    h1p = {"tv_node_above_tc": 0, "tc_above_fr_or_vertex": 0}
    tc_strict = 0
    for i in eval_idx:
        xi = x64[i]
        lam_h = float(xi.norm()) * dth / 2
        lp0 = lpf(xi.unsqueeze(0))[0]
        p0 = lp0.exp()
        yhat = int(p0.argmax())
        xs = ca.rotate(xi, thetas)
        lpn = lpf(xs)
        pn = lpn.exp()
        R = float(ca.chord_angle(lp0.expand_as(lpn), lpn, yhat).max())
        delta = float(cp.boundary_delta(p0))
        Lg = L_mix if is_ens else Ls[0]
        r_glob = Lg * lam_h / (2 * SQ2)
        lpk_all = [lp_member(k, xs) for k in range(ec.N_MEMBERS)] if is_ens else None
        r_nodes = []
        for j in range(m):                                     # confidence_adaptive.py remainders, verbatim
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
        cnt["node"] += int(R < delta)
        cnt["fr_global"] += int(R + r_glob < delta)
        cnt["fr_local"] += int(R + r_loc < delta)
        if not is_ens:
            with torch.no_grad():
                z = nets[0](xs)
            cnt["margin"] += int(cx.node_margin_certified(z, yhat, Ls[0], lam_h))
        else:
            py = pn[:, yhat]
            po = torch.cat([pn[:, :yhat], pn[:, yhat + 1:]], 1).max(1).values
            cnt["margin"] += int(float((py - po).min()) > (L_mean / SQ2) * lam_h)
        # matched_comparators.py / comparators_ext.py node terms, verbatim
        rest_x = float(mcm.minor_mass(lp0, yhat))
        tvj = mcm.tv_exact(lp0.expand_as(lpn), lpn, yhat)
        a_j = torch.arcsin(mcm.minor_mass(lpn, yhat).clamp(max=1.0).sqrt())
        rj = torch.tensor(r_nodes, dtype=torch.float64)
        fr_term = tvj + torch.sin(rj.clamp(max=HALF_PI))
        vx_term = rest_x + torch.sin((a_j + rj).clamp(max=HALF_PI)) ** 2
        if not is_ens:
            u = mcm.top_minor_mass(lpn)
            rho = torch.minimum(u * math.expm1(SQ2 * Ls[0] * lam_h), torch.full_like(u, Ls[0] * lam_h / (2 * SQ2)))
            brk = cx.logistic_bracket(lpn, yhat, Ls[0], lam_h)
            rho_log = cx.logistic_tv(lpn, Ls[0], lam_h)
        else:
            rho = torch.zeros(m, dtype=torch.float64)
            brk = torch.zeros(m, dtype=torch.float64)
            rho_log = torch.zeros(m, dtype=torch.float64)
            for k in range(ec.N_MEMBERS):
                uk = mcm.top_minor_mass(lpk_all[k])
                rho += torch.minimum(uk * math.expm1(SQ2 * Ls[k] * lam_h),
                                     torch.full_like(uk, Ls[k] * lam_h / (2 * SQ2)))
                brk += cx.logistic_bracket(lpk_all[k], yhat, Ls[k], lam_h)
                rho_log += cx.logistic_tv(lpk_all[k], Ls[k], lam_h)
            rho /= ec.N_MEMBERS
            brk /= ec.N_MEMBERS
            rho_log /= ec.N_MEMBERS
        top2 = pn.topk(2, dim=-1)
        cnt["adaptive_prob_margin"] += int(bool((top2.indices[:, 0] == yhat).all())
                                           and bool(((top2.values[:, 0] - top2.values[:, 1]) > 2 * rho).all()))
        logd_term = tvj + rho_log
        logv_term = rest_x + brk
        gf = torch.minimum(logd_term, logv_term)
        tgf = float(gf[int(gf.argmax())])
        # Theorem 3 terms
        tc = tc_terms(lp0, lpn, rj)
        tcg = tc_terms(lp0, lpn, torch.full((m,), r_glob, dtype=torch.float64))
        h1p["tv_node_above_tc"] += int((tvj > tc * (1 + 1e-12)).sum())
        h1p["tc_above_fr_or_vertex"] += int((tc > torch.minimum(fr_term, vx_term) * (1 + 1e-12) + 1e-18).sum())
        alltc = torch.minimum(gf, tc)
        ja = int(alltc.argmax())
        tc_strict += int(bool(tc[ja] < gf[ja] * (1 - 1e-12)))
        ttc, ttca, ttcg, tfr = float(tc.max()), float(alltc[ja]), float(tcg.max()), float(fr_term.max())
        # dense check
        lpd = lpf(ca.rotate(xi, thetas_d))
        e_ex = float(mcm.tv_exact(lp0.expand_as(lpd), lpd, yhat).max())
        for key, cert in (("tv_tc", ttc), ("tv_tc_all", ttca), ("tv_tc_glob", ttcg)):
            if e_ex > cert * (1 + 1e-9) + 1e-15:
                viol[key] += 1
        t_gf.append(tgf)
        t_tc.append(ttc)
        t_tca.append(ttca)
        t_tcg.append(ttcg)
        t_fr.append(tfr)
        emp.append(e_ex)
        loose_gf.append(tgf / max(e_ex, 1e-300))
    n = len(eval_idx)
    den = [max(e, 1e-300) for e in emp]
    loose = lambda v: [a / b for a, b in zip(v, den)]
    q = lambda v: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    ratio_tc_gf = [a / max(b, 1e-300) for a, b in zip(t_tc, t_gf)]
    return {"n_eval": n, "counts": cnt,
            "tv_gf": mcm.summ(t_gf),
            "looseness_gf": {"median": float(np.median(loose_gf)), "p90": float(np.percentile(loose_gf, 90))},
            "looseness_tc": q(loose(t_tc)), "looseness_tc_all": q(loose(t_tca)), "looseness_tc_glob": q(loose(t_tcg)),
            "looseness_fr_route": q(loose(t_fr)),
            "ratio_tc_over_gf": dict(q(ratio_tc_gf), share_below_1=float(np.mean([x < 1 for x in ratio_tc_gf]))),
            "tc_strict_min_share": tc_strict / n, "violations": viol, "h1_prime": h1p,
            "per_point": {"tv_tc": t_tc, "tv_gf": t_gf, "tv_tc_all": t_tca, "tv_tc_glob": t_tcg,
                          "fr_route": t_fr, "emp_tv_exact": emp}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    st = self_test()
    stv = self_test_vertex()
    print(f"self-tests passed (max rel deviation {st:.2e} moderate, {stv:.2e} near-vertex vs mpmath)", flush=True)
    grids = [121] if a.smoke else [121, 1201]
    m_dense = 2401 if a.smoke else ca.M_DENSE
    n_points = 25 if a.smoke else None
    config = {"grids": grids, "m_dense": m_dense, "n_points": n_points, "n_members": ec.N_MEMBERS,
              "spec": "registered 2026-11-21 19:26 +06 before the script was written",
              "smoke": a.smoke}
    out_path = RP.output_path(cp.OUT_DIR, "exact_conversion", a.smoke)
    if os.path.exists(out_path) and not a.smoke:
        raise RuntimeError(f"{out_path} exists: rename it before a rerun")
    ck = RP.ArmCheckpoint(RP.ckpt_path(cp.OUT_DIR, "exact_conversion", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__, [os.path.join(HERE, f) for f in
                                               ("comparators_ext.py", "matched_comparators.py", "confidence_adaptive.py")])
    ck.results["self_test_max_rel_dev"] = {"moderate_vs_naive": st, "near_vertex_vs_mpmath": stv}
    model0, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model0, x, y)
    assert all(tie[k] == released[k] for k in tie), "retrain does not reproduce the pilot"
    rel_m = json.load(open(os.path.join(cp.OUT_DIR, "matched_comparators.json")))
    rel_x = json.load(open(os.path.join(cp.OUT_DIR, "comparators_ext.json")))
    xtr, ytr = ec.released_training_sample()
    members = [model0] + [ec.train_member(k, xtr, ytr) for k in range(1, ec.N_MEMBERS)]
    nets = [torch.nn.Sequential(*[mm for mm in mdl.net]).double() for mdl in members]
    Ls = [float(np.prod([float(torch.linalg.matrix_norm(l.weight.detach(), ord=2))
                         for l in net if isinstance(l, torch.nn.Linear)])) for net in nets]
    assert Ls == rel_m["config"]["lipschitz"]["per_member_L"], "member constants differ from matched_comparators.py"
    x64 = x.double()

    def lp_member(k, xs):
        with torch.no_grad():
            return F.log_softmax(nets[k](xs), dim=-1)

    def lp_ens(xs):
        return torch.logsumexp(torch.stack([lp_member(k, xs) for k in range(ec.N_MEMBERS)]), 0) \
            - math.log(ec.N_MEMBERS)

    lpf = {"single": lambda xs: lp_member(0, xs), "ensemble": lp_ens}
    y_list = [int(t) for t in y]
    eval_idx = {}
    for arm in ("single", "ensemble"):
        lpb = lpf[arm](x64)
        idx = [i for i in range(cp.N_TEST) if int(lpb[i].argmax()) == y_list[i]]
        eval_idx[arm] = idx[:n_points] if n_points else idx
    ctx = {"lpf": lpf, "nets": nets, "Ls": Ls, "L_mix": math.sqrt(float(np.mean([v * v for v in Ls]))),
           "L_mean": float(np.mean(Ls)), "x64": x64, "eval_idx": eval_idx,
           "thetas_d": torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m_dense, dtype=torch.float64)}
    cells = ck.results.setdefault("cells", {})
    for arm in ("single", "ensemble"):
        for m in grids:
            key = f"{arm}_{m}"
            if key in cells:
                print(f"{key}: checkpointed, skipping", flush=True)
                continue
            res = run_cell(arm, m, ctx)
            if not a.smoke:                       # gating tie-ins
                rc = rel_m["results"][arm][str(m)]["counts"]
                for k in ("node", "fr_global", "fr_local", "margin", "adaptive_prob_margin"):
                    assert res["counts"][k] == rc[k], f"tie-in to matched_comparators.json failed: {key} {k}"
                rx = rel_x["cells"][key]
                assert res["tv_gf"] == rx["tv_gf"], f"tie-in to comparators_ext.json failed: {key} tv_gf"
                assert res["looseness_gf"] == rx["looseness_gf"], f"tie-in to comparators_ext.json failed: {key} looseness_gf"
            cells[key] = res
            ck.save()
            print(key, json.dumps({k: v for k, v in res.items() if k in ("counts", "violations", "h1_prime",
                                                                        "looseness_tc", "looseness_gf",
                                                                        "looseness_fr_route", "ratio_tc_over_gf")}),
                  flush=True)
    R = ck.results["cells"]
    kill = any(any(r["violations"].values()) or any(r["h1_prime"].values()) for r in R.values())
    single = {k: r for k, r in R.items() if k.startswith("single_")}
    ck.results["verdicts"] = {
        "H1_soundness": "KILL" if kill else "PASS",
        "H2_tc_100x_tighter_than_lecam_route": {k: r["looseness_tc"]["median"] <= r["looseness_fr_route"]["median"] / 100
                                                for k, r in single.items()},
        "H3_tc_le_geometry_free": {k: r["looseness_tc"]["median"] <= r["looseness_gf"]["median"]
                                   for k, r in single.items()}}
    ck.finish(out_path, a.smoke)
    print(json.dumps(ck.results["verdicts"], indent=2))
    assert not kill, "H1 KILL"


if __name__ == "__main__":
    main()
