"""
Negative control of the dense check of confidence_adaptive.py (single model, 121-node grid).

confidence_adaptive.py bounds the Fisher-Rao distance from every point between two grid nodes to the nearer node by a
per-node remainder kappa_j, and checks the resulting certificates on a dense grid of rotations. This control asks
whether that dense check could detect an under-estimated remainder. Over the evaluation points whose label
certificate holds, it records
  * the largest ratio of a dense point's Fisher-Rao distance to its nearest node over that node's remainder kappa_j,
    which must be at most 1 because the remainder is sound, and
  * the number of dense points that exceed the remainder when kappa_j is scaled by 1.0 (must be 0), 0.5, 0.1 and 0;
    a positive count at 0.5 or 0.1 shows that the check can fire.

The released record is run/dense_check_control.json (computed on 2026-10-03). A rerun writes
run/dense_check_control.rerun.json and compares it with the released record; the released record is never touched.
The benchmark network is retrained by continuum_certificate.retrain_released_pilot(), which stops unless it
reproduces the released pilot exactly. CPU thread settings and library versions change the reduction order, so a
rerun elsewhere may differ in the trailing digits of max_ratio_dist_over_kappa and, at scale 0, by a few points whose
distance is at the rounding level (a rerun with torch 2.15 on 12 threads gave 0.1344566 against 0.1344567 and one
more point at scale 0; the other counts were identical).

Run:  python dense_check_control.py      (CPU, a few minutes)
"""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certificate_pilot as cp  # noqa: E402
import continuum_certificate as cc  # noqa: E402
import confidence_adaptive as ca  # noqa: E402
import run_provenance as RP  # noqa: E402

RELEASED = os.path.join(HERE, "run", "dense_check_control.json")
RERUN = os.path.join(HERE, "run", "dense_check_control.rerun.json")


def dense_check_control():
    model0, x, y = cc.retrain_released_pilot()
    net = torch.nn.Sequential(*[mm for mm in model0.net]).double()
    L = float(np.prod([float(torch.linalg.matrix_norm(l.weight.detach(), ord=2))
                       for l in net if isinstance(l, torch.nn.Linear)]))
    x64 = x.double()
    t0 = time.time()

    def lp(xs):
        with torch.no_grad():
            return torch.nn.functional.log_softmax(net(xs), -1)

    m, M_DENSE = 121, ca.M_DENSE
    th = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, m, dtype=torch.float64)
    thd = torch.linspace(-cp.THETA_MAX, cp.THETA_MAX, M_DENSE, dtype=torch.float64)
    step = (M_DENSE - 1) // (m - 1)
    node_of = torch.round(torch.arange(M_DENSE) / step).long()
    dth = 2 * cp.THETA_MAX / (m - 1)
    lpb = lp(x64)
    idx = [i for i in range(cp.N_TEST) if int(lpb[i].argmax()) == int(y[i])]
    worst_ratio, viol = 0.0, {"0.5": 0, "0.1": 0, "0": 0, "1.0": 0}
    n_checked = 0
    for i in idx:
        xi = x64[i]
        lam_h = float(xi.norm()) * dth / 2
        r_glob = L * lam_h / (2 * math.sqrt(2))
        lp0 = lp(xi.unsqueeze(0))[0]
        yhat = int(lp0.argmax())
        lpn = lp(ca.rotate(xi, th))
        R = float(ca.chord_angle(lp0.expand_as(lpn), lpn, yhat).max())
        delta = float(cp.boundary_delta(lp0.exp()))
        kap = []
        for j in range(m):
            c = int(lpn[j].exp().argmax())
            kap.append(min(ca.f_local(ca.angle_to_vertex(lpn[j], c), lam_h, L), r_glob))
        if not (R + max(kap) < delta):
            continue
        n_checked += 1
        lpd = lp(ca.rotate(xi, thd))
        cd = lpd.exp().argmax(-1)
        for c in set(int(v) for v in cd):
            sel = cd == c
            dist = ca.chord_angle(lpd[sel], lpn[node_of[sel]], c)
            kj = torch.tensor([kap[int(n)] for n in node_of[sel]], dtype=torch.float64)
            pos = kj > 0
            if pos.any():
                worst_ratio = max(worst_ratio, float((dist[pos] / kj[pos]).max()))
            for s in viol:
                viol[s] += int((dist > float(s) * kj * (1 + 1e-9) + 1e-15).sum())
    return {"released": "confidence_adaptive.json (H1(b), single model, m = 121)",
            "n_points_checked": n_checked, "max_ratio_dist_over_kappa": worst_ratio,
            "violations_by_kappa_scale": viol,
            "check_can_fire": bool(viol["0.5"] > 0 or viol["0.1"] > 0),
            "seconds": round(time.time() - t0, 1),
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def main():
    if os.path.exists(RERUN):
        sys.exit(f"{RERUN} exists: move it aside before a rerun")
    out = RERUN if os.path.exists(RELEASED) else RELEASED
    rec = dense_check_control()
    RP.attach_provenance(rec, __file__)
    RP.finish_output(rec, out, is_smoke=False)
    if out == RERUN:
        with open(RELEASED, encoding="utf-8") as f:
            rel = json.load(f)
        keys = ("n_points_checked", "max_ratio_dist_over_kappa", "violations_by_kappa_scale", "check_can_fire")
        diff = {k: (rel[k], rec[k]) for k in keys if rel[k] != rec[k]}
        print("matches the released record" if not diff else f"differs from the released record: {diff}")


if __name__ == "__main__":
    main()
