"""
Extensions of the matched comparators.

Registered 2026-10-03 23:38, before this script ran.
Resumable: one unit per (arm, grid) cell, checkpointed atomically with
run_provenance.ArmCheckpoint; rerun resumes; --smoke uses separate file names.

1. Claims served.  (a) A geometry-free LOGISTIC vertex bound: for any class c, u = 1 - p_c satisfies
   |u'| <= sqrt2 L u (1 - u), so u(sigma) <= u0 E / (1 - u0 + u0 E), E = exp(sqrt2 L sigma) (attained by
   the K = 2 path of Theorem 2(iii) for every u0); with c = yhat, per node j (half-segment length lam_j)
       logv_j = (1 - p_x,yhat) + min( l_j , u_j + L lam_j / (2 sqrt2) ),
       l_j = u_j E_j / (1 - u_j + u_j E_j), u_j = 1 - p_j,yhat, E_j = exp(sqrt2 L lam_j),
   (mixture: the member-wise mean of the bracket, each member with its own L_k), and a short derivation
   shows logv_j <= the Fisher-Rao vertex term of matched_comparators.py at every node.  (b) The logistic TV
   remainder rho_log_j = min(log1p(u_j (E_j - 1)), L lam_j / (2 sqrt2)), u_j = 1 - max_c p_j,c
   (integrating the TV speed sqrt2 L u against the logistic u; mixture: member-wise mean).
   (c) The SEGMENT logit margin (single model): the argmax is constant on segment j iff the prolate
   spheroid {w : |w - z_j| + |w - z_{j+1}| <= L s_j} avoids every half-space {w_k >= w_yhat}:
   <n, (z_j + z_{j+1})/2> > sqrt(A^2 c^2 + B^2 (1 - c^2)), n = (e_yhat - e_k)/sqrt2, A = L s_j / 2,
   B^2 = A^2 - |z_{j+1} - z_j|^2 / 4, c = <n, unit focal axis>; exact for the full segment information
   and a superset of the per-node margin.  (d) The MEMBER-WISE logit margin (ensemble): if every
   member's per-node logit margin certifies yhat on the family, every member's argmax is yhat
   there, hence so is the mixture's.
2. Design.  As confidence_adaptive.py/matched_comparators.py: retrained pilot (tie-in), the ensemble_certificate.py members, the same evaluation
   sets, grids {121, 1201}, dense 24001; single model and ensemble.  Tie-in (gating): node, fr_global,
   fr_local, margin and adaptive_prob_margin counts reproduce matched_comparators.json exactly.
3. H1 (KILL): no dense point exceeds any new TV certificate (logistic direct, logistic vertex,
   combined geometry-free, combined with the Fisher-Rao terms); no dense point has 1 - q_yhat above
   its node's logistic bracket; no point certified by the segment or member-wise margins flips; no
   node has logv_j > the Fisher-Rao vertex term.
4. H2: segment-margin count >= per-node logit-margin count at both grids (theorem).
5. H3: the Fisher-Rao vertex term is never the strict minimum once logv_j is included (theorem).
6. H4 (descriptive): member-wise logit margin vs adaptive probability margin vs FR-local (ensemble).
   Descriptive, added at coding time (23:45, before any run): the share of points where the
   Fisher-Rao Le Cam term TV(p_x,p_j) + sin(min(r_j, pi/2)) is the strict minimum of all node terms
   (on the global branch Le Cam's sine beats the direct remainder L lam/(2 sqrt2) by sin(r)/r).
7. Output run/comparators_ext.json (smoke: comparators_ext.smoke.json).
8. Honesty: H2/H3 are implementation checks of theorems; H4 is descriptive; saturated benchmark.

Run:  python comparators_ext.py [--smoke] [--force-restart]
"""
import argparse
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
import run_provenance as RP  # noqa: E402

SQ2 = math.sqrt(2.0)
HALF_PI = math.pi / 2


def logistic_bracket(lp_nodes, cls, L, lam):
    """min(u E/(1 - u + u E), u + L lam/(2 sqrt2)) per node, u = 1 - p_cls, computed in log-odds."""
    u = mcm.minor_mass(lp_nodes, cls)
    logodds = torch.log(u) - torch.log1p(-u) + SQ2 * L * lam
    return torch.minimum(torch.sigmoid(logodds), u + L * lam / (2 * SQ2))


def logistic_tv(lp_nodes, L, lam):
    u = mcm.top_minor_mass(lp_nodes)
    return torch.minimum(torch.log1p(u * math.expm1(SQ2 * L * lam)),
                         torch.full_like(u, L * lam / (2 * SQ2)))


def segment_certified(z, yhat, L, seg_len):
    """Exact two-endpoint certificate: every segment's spheroid avoids every {w_k >= w_yhat}."""
    K = z.shape[1]
    zj, zn = z[:-1], z[1:]
    mid, d = (zj + zn) / 2, zn - zj
    dn = d.norm(dim=1)
    A = L * seg_len / 2
    B2 = A * A - dn * dn / 4
    assert bool((B2 >= -1e-9 * A * A).all()), "node logits farther apart than L s allows (invalid L)"
    B2 = B2.clamp(min=0.0)
    for k in range(K):
        if k == yhat:
            continue
        lhs = (mid[:, yhat] - mid[:, k]) / SQ2
        c = torch.where(dn > 0, (d[:, yhat] - d[:, k]) / (SQ2 * dn.clamp(min=1e-300)), torch.zeros_like(dn))
        h = torch.sqrt(A * A * c * c + B2 * (1 - c * c))
        if not bool((lhs > h).all()):
            return False
    return True


def node_margin_certified(z, yhat, L, lam):
    zy = z[:, yhat]
    zo = torch.cat([z[:, :yhat], z[:, yhat + 1:]], 1).max(1).values
    return float((zy - zo).min()) > SQ2 * L * lam


def run_cell(arm_name, m, ctx, smoke):
    lpf, is_ens, nets, Ls, L_mix, L_mean, x64, eval_idx, thetas_d = (
        ctx["lpf"][arm_name], arm_name == "ensemble", ctx["nets"], ctx["Ls"], ctx["L_mix"], ctx["L_mean"],
        ctx["x64"], ctx["eval_idx"][arm_name], ctx["thetas_d"])
    M_DENSE = len(thetas_d)
    thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
    dth = 2 * cp.THETA_MAX / (m - 1)

    def lp_member(k, xs):
        with torch.no_grad():
            return F.log_softmax(nets[k](xs), dim=-1)

    cnt = {"node": 0, "fr_global": 0, "fr_local": 0, "margin": 0, "adaptive_prob_margin": 0,
           "segment_margin": 0, "memberwise_node_margin": 0, "memberwise_segment_margin": 0}
    t_logd, t_logv, t_gf, t_all, emp = [], [], [], [], []
    loose_logd, loose_logv, loose_gf = [], [], []
    frv_strict, frl_strict, dom_viol = 0, 0, 0
    viol = {"tv_log_direct": 0, "tv_log_vertex": 0, "tv_gf": 0, "tv_all": 0, "logistic_remainder": 0,
            "segment_flip": 0, "memberwise_flip": 0}
    detect = {"tv_gf": 0.0, "logistic_remainder": 0.0}
    step = (M_DENSE - 1) // (m - 1)
    node_of = torch.round(torch.arange(M_DENSE) / step).long()
    for i in eval_idx:
        xi = x64[i]
        lam_h = float(xi.norm()) * dth / 2
        seg_len = 2 * lam_h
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
            cnt["margin"] += int(node_margin_certified(z, yhat, Ls[0], lam_h))
            seg_ok = segment_certified(z, yhat, Ls[0], seg_len)
            cnt["segment_margin"] += int(seg_ok)
            mw_node = mw_seg = False
        else:
            py = pn[:, yhat]
            po = torch.cat([pn[:, :yhat], pn[:, yhat + 1:]], 1).max(1).values
            cnt["margin"] += int(float((py - po).min()) > (L_mean / SQ2) * lam_h)
            seg_ok = False
            with torch.no_grad():
                zk = [nets[k](xs) for k in range(ec.N_MEMBERS)]
            mw_node = all(node_margin_certified(zk[k], yhat, Ls[k], lam_h) for k in range(ec.N_MEMBERS))
            mw_seg = all(segment_certified(zk[k], yhat, Ls[k], seg_len) for k in range(ec.N_MEMBERS))
            cnt["memberwise_node_margin"] += int(mw_node)
            cnt["memberwise_segment_margin"] += int(mw_seg)
        # matched_comparators.py terms, verbatim
        rest_x = float(mcm.minor_mass(lp0, yhat))
        tvj = mcm.tv_exact(lp0.expand_as(lpn), lpn, yhat)
        a_j = torch.arcsin(mcm.minor_mass(lpn, yhat).clamp(max=1.0).sqrt())
        rj = torch.tensor(r_nodes, dtype=torch.float64)
        fr_term = tvj + torch.sin(rj.clamp(max=HALF_PI))
        vx_term = rest_x + torch.sin((a_j + rj).clamp(max=HALF_PI)) ** 2
        if not is_ens:
            u = mcm.top_minor_mass(lpn)
            rho = torch.minimum(u * math.expm1(SQ2 * Ls[0] * lam_h), torch.full_like(u, Ls[0] * lam_h / (2 * SQ2)))
            brk = logistic_bracket(lpn, yhat, Ls[0], lam_h)
            rho_log = logistic_tv(lpn, Ls[0], lam_h)
        else:
            rho = torch.zeros(m, dtype=torch.float64)
            brk = torch.zeros(m, dtype=torch.float64)
            rho_log = torch.zeros(m, dtype=torch.float64)
            for k in range(ec.N_MEMBERS):
                uk = mcm.top_minor_mass(lpk_all[k])
                rho += torch.minimum(uk * math.expm1(SQ2 * Ls[k] * lam_h),
                                     torch.full_like(uk, Ls[k] * lam_h / (2 * SQ2)))
                brk += logistic_bracket(lpk_all[k], yhat, Ls[k], lam_h)
                rho_log += logistic_tv(lpk_all[k], Ls[k], lam_h)
            rho /= ec.N_MEMBERS
            brk /= ec.N_MEMBERS
            rho_log /= ec.N_MEMBERS
        top2 = pn.topk(2, dim=-1)
        cnt["adaptive_prob_margin"] += int(bool((top2.indices[:, 0] == yhat).all())
                                           and bool(((top2.values[:, 0] - top2.values[:, 1]) > 2 * rho).all()))
        # new terms
        logd_term = tvj + rho_log
        logv_term = rest_x + brk
        dom_viol += int((logv_term > vx_term * (1 + 1e-12) + 1e-18).sum())
        gf = torch.minimum(logd_term, logv_term)
        allm = torch.minimum(gf, torch.minimum(fr_term, vx_term))
        jg = int(gf.argmax())
        ja = int(allm.argmax())
        frv_strict += int(bool(vx_term[ja] < gf[ja] * (1 - 1e-12)))
        frl_strict += int(bool(fr_term[ja] < torch.minimum(gf[ja], vx_term[ja]) * (1 - 1e-12)))
        tlogd, tlogv, tgf, tall = float(logd_term.max()), float(logv_term.max()), float(gf[jg]), float(allm[ja])
        # dense checks
        lpd = lpf(ca.rotate(xi, thetas_d))
        e_ex = float(mcm.tv_exact(lp0.expand_as(lpd), lpd, yhat).max())
        for key, cert in (("tv_log_direct", tlogd), ("tv_log_vertex", tlogv), ("tv_gf", tgf), ("tv_all", tall)):
            if e_ex > cert * (1 + 1e-9) + 1e-15:
                viol[key] += 1
        if tgf > 0:
            detect["tv_gf"] = max(detect["tv_gf"], e_ex / tgf)
        rest_d = mcm.minor_mass(lpd, yhat)                     # 1 - q_yhat at every dense point
        bd = brk[node_of]
        viol["logistic_remainder"] += int((rest_d > bd * (1 + 1e-9) + 1e-15).sum())
        pos = bd > 0
        if bool(pos.any()):
            detect["logistic_remainder"] = max(detect["logistic_remainder"], float((rest_d[pos] / bd[pos]).max()))
        flipped = bool((lpd.argmax(-1) != yhat).any())
        if seg_ok and flipped:
            viol["segment_flip"] += 1
        if (mw_node or mw_seg) and flipped:
            viol["memberwise_flip"] += 1
        t_logd.append(tlogd)
        t_logv.append(tlogv)
        t_gf.append(tgf)
        t_all.append(tall)
        emp.append(e_ex)
        loose_logd.append(tlogd / max(e_ex, 1e-300))
        loose_logv.append(tlogv / max(e_ex, 1e-300))
        loose_gf.append(tgf / max(e_ex, 1e-300))
    n = len(eval_idx)
    if is_ens:
        cnt.pop("segment_margin")
    else:
        cnt.pop("memberwise_node_margin")
        cnt.pop("memberwise_segment_margin")
    summ = mcm.summ
    return {"n_eval": n, "counts": cnt,
            "tv_log_direct": summ(t_logd), "tv_log_vertex": summ(t_logv), "tv_gf": summ(t_gf),
            "tv_all": summ(t_all), "emp_tv_exact": {"median": float(np.median(emp)), "max": float(np.max(emp))},
            "looseness_log_direct": {"median": float(np.median(loose_logd)), "p90": float(np.percentile(loose_logd, 90))},
            "looseness_log_vertex": {"median": float(np.median(loose_logv)), "p90": float(np.percentile(loose_logv, 90))},
            "looseness_gf": {"median": float(np.median(loose_gf)), "p90": float(np.percentile(loose_gf, 90))},
            "fr_vertex_strict_min_share": frv_strict / n, "fr_lecam_strict_min_share": frl_strict / n,
            "domination_violations": dom_viol, "violations": viol, "detection_factors_max_ratio": detect}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    grids = [121] if a.smoke else [121, 1201]
    m_dense = 2401 if a.smoke else ca.M_DENSE
    n_points = 25 if a.smoke else None
    config = {"grids": grids, "m_dense": m_dense, "n_points": n_points, "n_members": ec.N_MEMBERS,
              "spec": "registered 2026-10-03 23:38 before the run",
              "smoke": a.smoke}
    out_path = RP.output_path(cp.OUT_DIR, "comparators_ext", a.smoke)
    if os.path.exists(out_path) and not a.smoke:
        raise RuntimeError(f"{out_path} exists: rename it before a rerun")
    ck = RP.ArmCheckpoint(RP.ckpt_path(cp.OUT_DIR, "comparators_ext", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__, [os.path.join(HERE, f) for f in
                                               ("matched_comparators.py", "confidence_adaptive.py")])
    model0, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(cp.OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model0, x, y)
    assert all(tie[k] == released[k] for k in tie), "retrain does not reproduce the pilot"
    rel_m = json.load(open(os.path.join(cp.OUT_DIR, "matched_comparators.json")))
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
            res = run_cell(arm, m, ctx, a.smoke)
            if not a.smoke:                       # gating tie-in to matched_comparators.py
                rc = rel_m["results"][arm][str(m)]["counts"]
                for k in ("node", "fr_global", "fr_local", "margin", "adaptive_prob_margin"):
                    assert res["counts"][k] == rc[k], f"tie-in to matched_comparators.json failed: {key} {k}"
            cells[key] = res
            ck.save()
            print(key, json.dumps({k: v for k, v in res.items() if k in ("counts", "violations", "domination_violations",
                                                                        "fr_vertex_strict_min_share")}), flush=True)
    R = ck.results["cells"]
    viol_any = any(any(r["violations"].values()) or r["domination_violations"] for r in R.values())
    ck.results["verdicts"] = {
        "H1_soundness": "KILL" if viol_any else "PASS",
        "H2_segment_ge_node_margin": {k: r["counts"]["segment_margin"] >= r["counts"]["margin"]
                                      for k, r in R.items() if "segment_margin" in r["counts"]},
        "H3_fr_vertex_never_strict_min": {k: r["fr_vertex_strict_min_share"] == 0.0 for k, r in R.items()}}
    ck.finish(out_path, a.smoke)
    print(json.dumps(ck.results["verdicts"], indent=2))
    assert not viol_any, "H1 KILL"


if __name__ == "__main__":
    main()
