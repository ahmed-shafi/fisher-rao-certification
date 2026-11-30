"""Verified-bounds comparator: interval bound propagation (IBP) over exact arc boxes.

EXPERIMENT SPEC (binding; registered 2026-10-10 12:47:16, before this file existed; this
docstring copies it).

1. Claim served. The related-work/discussion statement that deterministic verifiers bound the network over
   the whole transformed input set and certify continuously at this scale; and the request for the missing
   deterministic comparator, "verified logit bounds through softmax".

2. Design. The released pilot model retrained bitwise (continuum_certificate.retrain_released_pilot; STOP
   unless the float32 node statistics equal pilot_results.json), the released evaluation set (correctly
   classified at the identity, float64), the +-15 deg rotation family, and the paper's 121- and 1201-node
   grids. Per segment [t_j, t_{j+1}] the transformed input set is an exact circular arc of radius ||x||;
   its exact axis-aligned bounding box (endpoints plus any interior axis crossings), inflated by 1e-12 ||x||,
   is propagated by interval bound propagation through the MLP in float64, giving logit intervals. The
   label is certified on a segment iff for every k != y_hat the IBP lower bound of z_yhat - z_k (bounded
   through the last layer's weight-difference row) is > 0; a point is certified iff every segment is.
   TV: softmax intervals p_a^lo = e^(l_a)/(e^(l_a) + sum_(b!=a) e^(u_b)), p_a^hi = e^(u_a)/(e^(u_a) +
   sum_(b!=a) e^(l_b)) (log domain); per segment TV(p_x, q) <= min(sum_a max(p_x,a - p_a^lo, 0),
   sum_a max(p_a^hi - p_x,a, 0)), the top-class terms computed from minor masses (cancellation-free); the
   certified radius is the maximum over segments, capped at 1; the realized change is the maximum exact TV
   over the 24001-node dense grid (which contains every grid node).

3. Predictions (informed only by the paper's own concession that verifiers work at this scale).
   H1 (KILL on violation): no IBP-certified point flips at any dense node, and no dense node's realized TV
      exceeds the certificate of the segment containing it.
   H2: at 1201 nodes IBP certifies >= the node-test count (587, read from margin_control.json; >= the
      logit margin's count).
   H3: at 1201 nodes IBP's median certified-to-realized TV ratio <= the best coordinate certificate's
      median (comparators_ext.json single_1201 looseness_gf; displayed 1.2).
   Descriptive: the 121-node counts and ratios; wall time.

4. Output: run/interval_comparator.json (smoke: run/interval_comparator.smoke.json)
   {config, provenance, tie_in, units: {<m>: {n_eval, certified, violations_label, violations_tv,
   max_realized_over_cert, ratio_median, ratio_p90, cert_tv_median, cert_tv_max, realized_tv_median,
   per_point: [[certified, cert_tv, realized_tv], ...], seconds}}, summary, verdicts}.

5. Honesty. IBP is the simplest deterministic verifier (a tighter one, e.g. CROWN or DeepG polyhedra, only
   strengthens H2/H3). Floating-point IBP without directed rounding: soundness is checked empirically on
   the dense grid (H1) and the input boxes are inflated by 1e-12 ||x||. RESUMABLE: unit = grid size
   (run_provenance.ArmCheckpoint); smoke and real outputs never share a file.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import certificate_pilot as cp   # noqa: E402
import confidence_adaptive as ca   # noqa: E402
import continuum_certificate as cc   # noqa: E402
import run_provenance as RP   # noqa: E402

OUT_DIR = os.path.join(HERE, "run")
# NOTE: no global default-dtype change -- the retrain must run in float32 for the bitwise tie-in;
# every float64 tensor below is created with an explicit dtype or from a float64 input.


def tv_exact(lp_ref, lp, c):
    """TV between lp_ref and each row of lp, cancellation-free (as in matched_comparators)."""
    pm = torch.cat([lp_ref[..., :c], lp_ref[..., c + 1:]], -1).exp()
    qm = torch.cat([lp[..., :c], lp[..., c + 1:]], -1).exp()
    return 0.5 * ((pm - qm).abs().sum(-1) + (qm.sum(-1) - pm.sum(-1)).abs())


def arc_boxes(xi, thetas):
    """Exact axis-aligned boxes of the arcs {rotate(xi, t): t in [t_j, t_{j+1}]} (counter-clockwise)."""
    rho = float(xi.norm())
    phi0 = math.atan2(float(xi[1]), float(xi[0]))
    pa, pb = phi0 + thetas[:-1], phi0 + thetas[1:]
    ca_, cb_, sa, sb = torch.cos(pa), torch.cos(pb), torch.sin(pa), torch.sin(pb)
    xmin, xmax = torch.minimum(ca_, cb_), torch.maximum(ca_, cb_)
    ymin, ymax = torch.minimum(sa, sb), torch.maximum(sa, sb)

    def contains(target):   # some target + 2 pi k lies in [pa, pb]
        k = torch.ceil((pa - target) / (2 * math.pi))
        return target + 2 * math.pi * k <= pb

    one = torch.ones_like(xmax)
    xmax = torch.where(contains(0.0), one, xmax)
    xmin = torch.where(contains(math.pi), -one, xmin)
    ymax = torch.where(contains(math.pi / 2), one, ymax)
    ymin = torch.where(contains(-math.pi / 2), -one, ymin)
    pad = 1e-12 * rho
    lo = rho * torch.stack([xmin, ymin], 1) - pad
    hi = rho * torch.stack([xmax, ymax], 1) + pad
    return lo, hi


def ibp_hidden(layers, lo, hi):
    """Bounds after the last hidden ReLU (all layers but the final Linear)."""
    l, u = lo, hi
    for W, b in layers[:-1]:
        c, r = (l + u) / 2, (u - l) / 2
        c2, r2 = c @ W.T + b, r @ W.abs().T
        l, u = (c2 - r2).clamp_min(0), (c2 + r2).clamp_min(0)
    return l, u


def segment_bounds(layers, lo, hi, yhat):
    """Per segment: min over k != yhat of the IBP lower bound of z_yhat - z_k, and logit intervals."""
    hl, hu = ibp_hidden(layers, lo, hi)
    W, b = layers[-1]
    c, r = (hl + hu) / 2, (hu - hl) / 2
    zl, zu = c @ W.T + b - r @ W.abs().T, c @ W.T + b + r @ W.abs().T
    margins = []
    for k in range(W.shape[0]):
        if k == yhat:
            continue
        w, bb = W[yhat] - W[k], b[yhat] - b[k]
        margins.append(c @ w - r @ w.abs() + bb)
    return torch.stack(margins, 1).min(1).values, zl, zu


def tv_bound(lp0, zl, zu, c):
    """Per segment upper bound on TV(p_x, q) over q with logits in [zl, zu] (log domain, cancellation-free)."""
    K = zl.shape[1]
    others = [b for b in range(K) if b != c]
    lse = lambda t: torch.logsumexp(t, dim=-1)
    # log p_a^lo, log p_a^hi for every class
    lplo = torch.stack([zl[:, a] - lse(torch.stack([zl[:, a]] + [zu[:, b] for b in range(K) if b != a], 1))
                        for a in range(K)], 1)
    lphi = torch.stack([zu[:, a] - lse(torch.stack([zu[:, a]] + [zl[:, b] for b in range(K) if b != a], 1))
                        for a in range(K)], 1)
    px = lp0.exp()
    m_x = torch.logsumexp(lp0[others], 0).exp()                                  # 1 - p_x,c
    m_lo = (lse(torch.stack([zu[:, b] for b in others], 1))
            - lse(torch.stack([zl[:, c]] + [zu[:, b] for b in others], 1))).exp()  # 1 - p_c^lo
    m_hi = (lse(torch.stack([zl[:, b] for b in others], 1))
            - lse(torch.stack([zu[:, c]] + [zl[:, b] for b in others], 1))).exp()  # 1 - p_c^hi
    s1 = (m_lo - m_x).clamp_min(0)
    s2 = (m_x - m_hi).clamp_min(0)
    for a in others:
        s1 = s1 + (px[a] - lplo[:, a].exp()).clamp_min(0)
        s2 = s2 + (lphi[:, a].exp() - px[a]).clamp_min(0)
    return torch.minimum(s1, s2).clamp_max(1.0)


def run_grid(m, layers, net, x64, eval_idx, m_dense):
    thetas = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
    thetas_d = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m_dense, dtype=torch.float64)
    q = (m_dense - 1) // (m - 1)
    seg_of_dense = torch.clamp(torch.arange(m_dense) // q, max=m - 2)
    cert_n = viol_l = viol_t = viol_t_strict = 0
    worst, per_point = 0.0, []
    for i in eval_idx:
        xi = x64[i]
        with torch.no_grad():
            lp0 = F.log_softmax(net(xi.unsqueeze(0)), -1)[0]
            yhat = int(lp0.argmax())
            lo, hi = arc_boxes(xi, thetas)
            marg, zl, zu = segment_bounds(layers, lo, hi, yhat)
            certified = bool((marg > 0).all())
            tvseg = tv_bound(lp0, zl, zu, yhat)
            lpd = F.log_softmax(net(ca.rotate(xi, thetas_d)), -1)
            flips = lpd.argmax(-1) != yhat
            tvd = tv_exact(lp0, lpd, yhat)
        bound_at_dense = tvseg[seg_of_dense]
        cert_n += certified
        viol_l += int(certified and bool(flips.any()))
        viol_t += int(bool((tvd > bound_at_dense * (1 + 1e-9) + 1e-15).any()))   # comparators_ext tolerance
        viol_t_strict += int(bool((tvd > bound_at_dense).any()))                 # no tolerance (H1 uses this)
        worst = max(worst, float((tvd / bound_at_dense.clamp_min(1e-300)).max()))
        per_point.append([int(certified), float(tvseg.max()), float(tvd.max())])
    cert_tv = np.array([p[1] for p in per_point])
    real = np.array([p[2] for p in per_point])
    ratio = cert_tv / np.maximum(real, 1e-300)   # comparators_ext convention (looseness = cert / max(emp, 1e-300))
    return {"n_eval": len(eval_idx), "certified": int(cert_n), "violations_label": int(viol_l),
            "violations_tv": int(viol_t), "violations_tv_strict": int(viol_t_strict),
            "max_realized_over_cert": worst,
            "ratio_median": float(np.median(ratio)), "ratio_p90": float(np.quantile(ratio, 0.9)),
            "cert_tv_median": float(np.median(cert_tv)), "cert_tv_max": float(cert_tv.max()),
            "realized_tv_median": float(np.median(real)), "per_point": per_point}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    out_path = RP.output_path(OUT_DIR, "interval_comparator", a.smoke)
    if os.path.exists(out_path) and not a.smoke:
        raise RuntimeError(f"{out_path} exists: rename it before a rerun")
    model, x, y = cc.retrain_released_pilot()
    released = json.load(open(os.path.join(OUT_DIR, "pilot_results.json")))
    tie = cc.node_stats_float32(model, x, y)
    if not all(tie[k] == released[k] for k in tie):
        raise RuntimeError("retrain does not reproduce the released pilot -- STOP")
    kinds = [type(m_).__name__ for m_ in model.net]
    assert kinds == ["Linear", "ReLU", "Linear", "ReLU", "Linear"], kinds   # the IBP below assumes this
    net = torch.nn.Sequential(*[m_ for m_ in model.net]).double()
    layers = [(l.weight.detach().double(), l.bias.detach().double())
              for l in net if isinstance(l, torch.nn.Linear)]
    x64 = x.double()
    with torch.no_grad():
        lpb = F.log_softmax(net(x64), -1)
    eval_idx = [i for i in range(cp.N_TEST) if int(lpb[i].argmax()) == int(y[i])]
    rel_mc = json.load(open(os.path.join(OUT_DIR, "matched_comparators.json")))
    if len(eval_idx) != rel_mc["results"]["single"]["121"]["n_eval"]:
        raise RuntimeError("evaluation set differs from the released comparators' -- STOP")
    grids, m_dense = ([11, 21], 801) if a.smoke else (list(ca.GRIDS), ca.M_DENSE)
    if a.smoke:
        eval_idx = eval_idx[:25]
    ctrl = json.load(open(os.path.join(OUT_DIR, "margin_control.json")))
    ext = json.load(open(os.path.join(OUT_DIR, "comparators_ext.json")))
    config = {"spec_id": "interval_comparator", "grids": grids, "m_dense": m_dense, "n_eval": len(eval_idx),
              "verifier": "interval bound propagation over exact arc boxes (float64, inflated 1e-12 ||x||)",
              "node_test_count_1201": ctrl["grids"]["1201"]["node_test"],
              "best_coordinate_median_1201": ext["cells"]["single_1201"]["looseness_gf"]["median"],
              "registered": "2026-10-10 12:47:16, before any code", "smoke": a.smoke}
    ck = RP.ArmCheckpoint(RP.ckpt_path(OUT_DIR, "interval_comparator", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__)
    ck.results["tie_in"] = {"pilot_float32_node_stats": True}
    units = ck.results.setdefault("units", {})
    for m in grids:
        key = str(m)
        if key in units:
            continue
        t0 = time.time()
        rec = run_grid(m, layers, net, x64, eval_idx, m_dense)
        rec["seconds"] = round(time.time() - t0, 1)
        units[key] = rec
        ck.save()
        print(f"unit {key}: " + json.dumps({k: v for k, v in rec.items() if k != "per_point"}), flush=True)
        # test-only: a kill window for the kill-and-resume driver (smoke units take ~0.1 s); computation unchanged
        time.sleep(float(os.environ.get("IG_TEST_UNIT_PAUSE", "0")))
    last = units[str(grids[-1])]
    ck.results["summary"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("per_point", "seconds")}
                             for k, v in units.items()}   # timings stay in units (resume-identity check)
    ck.results["verdicts"] = {
        "H1_sound": all(u["violations_label"] == 0 and u["violations_tv_strict"] == 0 for u in units.values()),
        "H2_reaches_node_test_count": bool(last["certified"] >= config["node_test_count_1201"]),
        "H3_ratio_le_best_coordinate": bool(last["ratio_median"] <= config["best_coordinate_median_1201"]),
        "H3_ratio_le_displayed_1_2": bool(last["ratio_median"] <= 1.2)}
    if not ck.results["verdicts"]["H1_sound"]:
        print("H1 VIOLATED -- KILL: soundness failure recorded", flush=True)
    ck.finish(out_path, a.smoke)
    print("VERDICTS", json.dumps(ck.results["verdicts"]), flush=True)


if __name__ == "__main__":
    main()
