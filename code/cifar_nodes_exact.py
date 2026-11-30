"""
Theorem 3 of the article (the exact position-aware conversion) on pretrained CIFAR-10 and CIFAR-100 nodes.

Registered 2026-11-21 19:26 +06, before any code, download or run.
Resumable: one unit per (dataset, budget, 1000-image chunk), checkpointed atomically with
run_provenance.ArmCheckpoint; a rerun resumes; --smoke uses separate file names (one 1000-image unit per dataset at
+-15 degrees, so the CIFAR-10 tie-in is exact in the smoke run too).

1. Claim served.  With centre = reference = p_x and R = max_j d_FR(p_x, p_j) (the node displacement),
       C = max over nonempty proper events A of [ sin^2(min{arcsin sqrt p_x(A) + R, pi/2}) - p_x(A) ]
   is the best bound on the node total variation T = max_j TV(p_x, p_j) that uses only p_x and R (Theorem 3(i));
   the Le Cam route of cifar_pretrained_nodes.py uses sin(min(R, pi/2)).  Measured: C/T against sin R/T (its
   "Le Cam ratio"), over node-certified images (as there) and over all evaluated images.
2. Models and data.  CIFAR-10: chenyaofo cifar10_resnet20 through the cifar_pretrained_nodes.py code path (cifar_pretrained_nodes
   functions, imported).  CIFAR-100: chenyaofo cifar100_resnet20 (cifar100_resnet20-23dac2f1.pt, sha256 checked
   against the 8-hex prefix, size 1162479 bytes; published top-1 68.83%), the same transcribed architecture with 100
   outputs; CIFAR-100 test set via torchvision, cached in ~/.cache/ig-data.  Weights loaded with weights_only=True.
   Normalization tie-in (gating; STOP): the candidate that reproduces the published accuracy within 0.1 percentage
   points (the closest if several); CIFAR-10 must also pick the normalization of cifar_pretrained_nodes.json.
3. Family and units.  As cifar_pretrained_nodes.py: rotation about the centre (bilinear, zero fill), budgets 15 and 30 degrees,
   121 nodes; evaluation set = test images classified correctly at theta = 0.  No continuum part.
4. Tie-in (CIFAR-10; gating, STOP): per unit, n_eval, node_cert, node_test, cert_flipped ==
   cifar_pretrained_nodes.json exactly; per-image u0, delta, lecam_ratio, vertex_ratio within relative 1e-9.
5. Computation of C (cancellation-free).  h(s) = sin^2(min{arcsin sqrt s + R, pi/2}) - s for an event of mass s:
   with theta = arcsin sqrt s:  h = sin R sin(2 theta + R) if theta + R <= pi/2, else 1 - s;
   for the complement event of mass 1 - m, theta' = arcsin sqrt m:  h = sin R sin(2 theta' - R) if theta' >= R,
   else m.  R for C is computed cancellation-free: sqrt p_k - sqrt q_k = sqrt q_k expm1((log p_k - log q_k)/2) and
   sqrt p_c - sqrt q_c = (u_q - u_p)/(sqrt p_c + sqrt q_c) for the predicted class c (the chord R of cifar_pretrained_nodes.py is kept for the
   tie-in, the certification mask and sin R/T).  CIFAR-10: enumeration over the 511 nonempty subsets B of the nine
   non-predicted classes (A = B and A = complement of B cover every nonempty proper event); check against the closed
   form max(h(u), h(1 - u)) wherever u = 1 - p_x,yhat <= (1 - sin R)/2.  CIFAR-100: the closed form where it
   applies (exact there: h is unimodal in theta with its peak at s = (1 - sin R)/2, and every event mass is <= u or
   >= 1 - u); elsewhere the sound fallback sin(min(R, pi/2)); the fallback count is reported.
6. H1 (KILL): no node-certified image flips at a node, both datasets.  H1' (KILL): T <= C (1 + 1e-12) and
   C <= sin(min(R, pi/2)) (1 + 1e-12) for every evaluated image; CIFAR-10 enumeration == closed form where it
   applies (rel 1e-12).
7. H2: CIFAR-10, median C/T over node-certified images <= 1.5 at both budgets.  H3: CIFAR-10,
   median(sin R/T) / median(C/T) >= 5 at 15 degrees.  H4: CIFAR-100, median C/T over node-certified images <= 2.5
   at both budgets, and median sin R/T >= 2 at 15 degrees.  Descriptive: accuracies; u0 median/p10/p90; delta;
   node-cert and node-test counts; C/T and sin R/T over all evaluated images; fallback count.
8. Output run/cifar_nodes_exact.json (both datasets; refuses to overwrite; smoke: cifar_nodes_exact.smoke.json).
9. Honesty.  Node-level statements only; one public model per dataset; zero fill alters corners; the predictions
   were informed by the released CIFAR-10 summaries, not by any run of this code.

Run:  python cifar_nodes_exact.py [--dataset {cifar10,cifar100,all}] [--smoke] [--force-restart]
(one process at a time: both datasets share one checkpoint; the output is written once every unit exists)
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import cifar_pretrained_nodes as cpn  # noqa: E402
import run_provenance as RP  # noqa: E402

OUT_DIR = cpn.OUT_DIR
CACHE = cpn.CACHE
HALF_PI = math.pi / 2
C100_URL = ("https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/"
            "cifar100_resnet20-23dac2f1.pt")
DATASETS = {
    "cifar10": {"url": cpn.WEIGHTS_URL, "acc": cpn.PUBLISHED_ACC, "classes": 10, "size": None,
                "norms": {"std_a": cpn.NORMS["std_a"], "std_b": cpn.NORMS["std_b"]}},
    "cifar100": {"url": C100_URL, "acc": 0.6883, "classes": 100, "size": 1162479,
                 "norms": {"c100": ((0.5070, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)),
                           "std_a": cpn.NORMS["std_a"], "std_b": cpn.NORMS["std_b"]}},
}
BUDGETS = cpn.BUDGETS
M_GRID = cpn.M_GRID
CHUNK = cpn.CHUNK


# ---------------------------------------------------------------- assets
def fetch(url, size=None):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(url))
    if not os.path.exists(path):
        tmp = path + ".tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    digest = cpn.sha256(path)
    prefix = os.path.basename(url).rsplit("-", 1)[1].split(".")[0]
    assert digest.startswith(prefix), f"weights hash {digest[:12]} does not match the published prefix {prefix}"
    if size is not None:
        assert os.path.getsize(path) == size, f"weights size {os.path.getsize(path)} != {size}"
    return path, digest


def load_test(ds):
    if ds == "cifar10":
        return cpn.load_test_set()
    import torchvision
    d = torchvision.datasets.CIFAR100(root=CACHE, train=False, download=True)
    x = torch.tensor(np.asarray(d.data), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    return x, torch.tensor(d.targets)


def normalize(x, ms):
    mean, std = (torch.tensor(v, dtype=x.dtype).view(1, 3, 1, 1) for v in ms)   # as cpn.normalize
    return (x - mean) / std


def log_probs(model, x, ms):
    with torch.no_grad():
        return F.log_softmax(model(normalize(x, ms)).double(), dim=-1)


# ---------------------------------------------------------------- Theorem 3
def drop(lp, c):
    return torch.cat([lp[..., :c], lp[..., c + 1:]], -1)


def fr_angle_acc(lp_ref, lp, c):
    """Fisher-Rao angle arccos BC between rows, cancellation-free (c = the reference's predicted class)."""
    a, b = drop(lp_ref, c), drop(lp, c)
    h = 0.5 * (a - b)
    dk = torch.where(h.abs() < 1, (0.5 * b).exp() * torch.expm1(h), (0.5 * a).exp() - (0.5 * b).exp())
    g = b - a
    du = torch.where(g.abs() < 1, a.exp() * torch.expm1(g), b.exp() - a.exp()).sum(-1)       # u_q - u_p
    top = du / ((0.5 * lp_ref[..., c]).exp() + (0.5 * lp[..., c]).exp())                    # sqrt p_c - sqrt q_c
    d = torch.sqrt(dk.pow(2).sum(-1) + top.pow(2))
    return 2 * torch.arcsin((d / 2).clamp(max=1.0))


def h_low(s, R):
    """h for an event of mass s (sin^2(min(arcsin sqrt s + R, pi/2)) - s)."""
    th = torch.arcsin(s.clamp(min=0.0, max=1.0).sqrt())
    return torch.where(th + R <= HALF_PI, torch.sin(R) * torch.sin(2 * th + R), 1.0 - s)


def h_high(m, R):
    """h for an event whose complement has mass m."""
    th = torch.arcsin(m.clamp(min=0.0, max=1.0).sqrt())
    return torch.where(th >= R, torch.sin(R) * torch.sin(2 * th - R), m)


def subset_matrix(n):
    rows = [[1.0 if k in comb else 0.0 for k in range(n)]
            for size in range(1, n + 1) for comb in itertools.combinations(range(n), size)]
    return torch.tensor(rows, dtype=torch.float64)                                        # (2^n - 1) x n


def c_closed(u, R):
    return torch.maximum(h_low(u, R), h_high(u, R))


def c_enum(lp0, yhat, R, S):
    """Exact C by enumeration (K = 10): masses of every nonempty subset B of the non-predicted classes."""
    q = torch.stack([drop(lp0[i], int(yhat[i])).exp() for i in range(len(yhat))])          # B x 9
    s = q @ S.T                                                                          # B x 511
    Rb = R.unsqueeze(1)
    return torch.maximum(h_low(s, Rb), h_high(s, Rb)).max(1).values


def self_test(seed=777, n=300):
    """C formulas against 50-digit mpmath over every event (K = 3..6, near-vertex and moderate cases)."""
    from mpmath import mp, mpf, asin as masin, sin as msin, sqrt as msqrt, pi as mpi
    mp.dps = 50
    g = np.random.default_rng(seed)
    worst_enum, worst_closed = 0.0, 0.0
    for t in range(n):
        K = int(g.integers(3, 7))
        lp = np.log(g.dirichlet(np.ones(K) * 0.5)) if t % 2 else np.log(np.r_[1.0, 10.0 ** g.uniform(-9, -2, K - 1)])
        lp = lp - np.logaddexp.reduce(lp)
        R = float(10.0 ** g.uniform(-6, 0.1))
        lpt = torch.tensor(lp).unsqueeze(0)
        yhat = torch.tensor([int(np.argmax(lp))])
        Rt = torch.tensor([min(R, HALF_PI)], dtype=torch.float64)
        S = subset_matrix(K - 1)
        fast = float(c_enum(lpt, yhat, Rt, S)[0])
        P = [mp.e ** mpf(float(v)) for v in lp]
        Z = sum(P)
        P = [v / Z for v in P]
        best = mpf(0)
        for size in range(1, K):
            for A in itertools.combinations(range(K), size):
                s = sum(P[i] for i in A)
                best = max(best, msin(min(masin(msqrt(s)) + mpf(float(Rt[0])), mpi / 2)) ** 2 - s)
        worst_enum = max(worst_enum, abs(fast - float(best)) / max(float(best), 1e-300))
        u = float(1 - P[int(yhat[0])])
        if u <= (1 - math.sin(float(Rt[0]))) / 2:
            cl = float(c_closed(torch.tensor([u], dtype=torch.float64), Rt)[0])
            worst_closed = max(worst_closed, abs(cl - float(best)) / max(float(best), 1e-300))
    assert worst_enum < 1e-10 and worst_closed < 1e-10, f"C self-test failed: {worst_enum:.2e} {worst_closed:.2e}"
    return worst_enum, worst_closed


# ---------------------------------------------------------------- one unit
def run_unit(model, ms, xb, yb, budget, K, S):
    thetas = np.linspace(-budget, budget, M_GRID)
    lp0 = log_probs(model, xb, ms)                                   # as in cifar_pretrained_nodes.py: full chunk first
    keep = (lp0.argmax(-1) == yb).nonzero().flatten()
    xb, lp0 = xb[keep], lp0[keep]
    yhat = lp0.argmax(-1)
    lpn = torch.stack([log_probs(model, cpn.rotate_batch(xb, float(t)), ms) for t in thetas], 1)   # B x m x K
    R = torch.stack([cpn.chord_angle(lp0, lpn[:, j]) for j in range(M_GRID)], 1).max(1).values
    delta = cpn.boundary_delta(lp0)
    cert = R < delta
    flips = (lpn.argmax(-1) != yhat.unsqueeze(1)).any(1)
    n = len(keep)
    rec = {"n_eval": int(n), "node_cert": int(cert.sum()), "node_test": int((~flips).sum()),
           "cert_flipped": int((cert & flips).sum())}
    u0 = torch.stack([cpn.minor_mass(lp0[i], int(yhat[i])) for i in range(n)])
    tvmax = torch.stack([cpn.tv_exact(lp0[i], lpn[i], int(yhat[i])).max() for i in range(n)])
    uj = torch.stack([cpn.minor_mass(lpn[i], int(yhat[i])).max() for i in range(n)])
    rec["u0"] = u0.tolist()
    rec["delta"] = delta.tolist()
    sinR = torch.sin(R.clamp(max=HALF_PI))
    rec["lecam_ratio"] = (sinR / tvmax.clamp(min=1e-300))[cert].tolist()
    rec["vertex_ratio"] = ((u0 + uj) / tvmax.clamp(min=1e-300))[cert].tolist()
    # Theorem 3
    Ra = torch.stack([fr_angle_acc(lp0[i].expand_as(lpn[i]), lpn[i], int(yhat[i])).max() for i in range(n)])
    Ra = Ra.clamp(max=HALF_PI)
    closed = u0 <= (1 - torch.sin(Ra)) / 2
    Cc = c_closed(u0, Ra)
    lecam_a = torch.sin(Ra)
    if K == 10:
        Ce = c_enum(lp0, yhat, Ra, S)
        dev = ((Ce - Cc).abs() / Ce.clamp(min=1e-300))[closed]
        rec["enum_vs_closed_max_rel"] = float(dev.max()) if len(dev) else 0.0
        C = Ce
    else:
        C = torch.where(closed, Cc, lecam_a)
    rec["T"] = tvmax.tolist()
    rec["C"] = C.tolist()
    rec["R_chord"] = R.tolist()
    rec["R_acc"] = Ra.tolist()
    rec["cert"] = cert.tolist()
    rec["closed_form"] = closed.tolist()
    rec["h1_prime"] = {"T_above_C": int((tvmax > C * (1 + 1e-12)).sum()),
                       "C_above_lecam": int((C > lecam_a * (1 + 1e-12)).sum()),
                       "enum_vs_closed": int(K == 10 and rec["enum_vs_closed_max_rel"] > 1e-12)}
    rec["R_acc_vs_chord_max_rel"] = float(((Ra - R.clamp(max=HALF_PI)).abs() / Ra.clamp(min=1e-300)).max()) if n else 0.0
    return rec


def tie_in(rec, ref, key):
    for k in ("n_eval", "node_cert", "node_test", "cert_flipped"):
        assert rec[k] == ref[k], f"tie-in to cifar_pretrained_nodes.json failed: {key} {k} {rec[k]} != {ref[k]}"
    for k in ("u0", "delta", "lecam_ratio", "vertex_ratio"):
        a, b = np.asarray(rec[k]), np.asarray(ref[k])
        assert a.shape == b.shape, f"tie-in failed: {key} {k} length"
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
        assert (rel <= 1e-9).all(), f"tie-in failed: {key} {k} max rel {rel.max():.2e}"


def summarize(units, ds, budget):
    recs = [units[k] for k in sorted(units) if k.startswith(f"{ds}_b{budget:g}_")]
    cat = lambda f: np.asarray([v for r in recs for v in r[f]])
    T, C, Rc, cert, closed = cat("T"), cat("C"), cat("R_chord"), cat("cert").astype(bool), cat("closed_form").astype(bool)
    Tc = np.maximum(T, 1e-300)
    ct = C / Tc
    lt = np.sin(np.minimum(Rc, HALF_PI)) / Tc
    q = lambda v: ({"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                    "p90": float(np.percentile(v, 90))} if len(v) else None)
    u0, dl = cat("u0"), cat("delta")
    return {"n_eval": int(sum(r["n_eval"] for r in recs)), "node_cert": int(cert.sum()),
            "node_test": int(sum(r["node_test"] for r in recs)), "cert_flipped": int(sum(r["cert_flipped"] for r in recs)),
            "u0": q(u0), "delta": {"median": float(np.median(dl)), "p10": float(np.percentile(dl, 10))},
            "C_over_T_cert": q(ct[cert]), "C_over_T_all": q(ct),
            "lecam_over_T_cert": q(lt[cert]), "lecam_over_T_all": q(lt),
            "lecam_ratio_median_v1_form": float(np.median(cat("lecam_ratio"))) if cert.any() else None,
            "fallback_count_cert": int((~closed & cert).sum()), "fallback_count_all": int((~closed).sum()),
            "h1_prime": {k: int(sum(r["h1_prime"][k] for r in recs)) for k in recs[0]["h1_prime"]},
            "R_acc_vs_chord_max_rel": float(max(r["R_acc_vs_chord_max_rel"] for r in recs)),
            "enum_vs_closed_max_rel": (float(max(r["enum_vs_closed_max_rel"] for r in recs))
                                       if "enum_vs_closed_max_rel" in recs[0] else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "cifar100", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    st = self_test()
    print(f"self-test passed (max rel deviation: enumeration {st[0]:.2e}, closed form {st[1]:.2e})", flush=True)
    budgets = [15.0] if a.smoke else BUDGETS
    n_images = CHUNK if a.smoke else 10000
    config = {"datasets": list(DATASETS), "budgets_deg": budgets, "m_grid": M_GRID, "chunk": CHUNK,
              "n_images": n_images,
              "spec": "registered 2026-11-21 19:26 +06 before any code, download or run",
              "smoke": a.smoke}
    out_path = RP.output_path(OUT_DIR, "cifar_nodes_exact", a.smoke)
    if os.path.exists(out_path) and not a.smoke:
        raise RuntimeError(f"{out_path} exists: rename it before a rerun")
    ck = RP.ArmCheckpoint(RP.ckpt_path(OUT_DIR, "cifar_nodes_exact", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__, [os.path.join(HERE, "cifar_pretrained_nodes.py")])
    ck.results["self_test_max_rel_dev"] = {"enumeration": st[0], "closed_form": st[1]}
    v1 = json.load(open(os.path.join(OUT_DIR, "cifar_pretrained_nodes.json")))
    units = ck.results.setdefault("units", {})
    meta = ck.results.setdefault("datasets", {})
    todo = list(DATASETS) if a.dataset == "all" else [a.dataset]
    for ds in todo:
        spec = DATASETS[ds]
        wpath, wsha = fetch(spec["url"], spec["size"])
        x_all, y_all = load_test(ds)
        assert len(x_all) == 10000
        model = cpn.CifarResNet(num_classes=spec["classes"])
        model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        model.eval()
        accs = {}
        for name, ms in spec["norms"].items():
            correct = 0
            for i in range(0, len(x_all), 1000):
                with torch.no_grad():
                    correct += int((model(normalize(x_all[i:i + 1000], ms)).argmax(-1) == y_all[i:i + 1000]).sum())
            accs[name] = correct / len(x_all)
        ok = {k: abs(v - spec["acc"]) <= 0.001 for k, v in accs.items()}
        assert any(ok.values()), f"{ds}: no candidate normalization reproduces {spec['acc']}: {accs}"
        norm = min((k for k in ok if ok[k]), key=lambda k: abs(accs[k] - spec["acc"]))
        if ds == "cifar10":
            assert norm == v1["config"]["normalization"], "CIFAR-10 normalization differs from cifar_pretrained_nodes.py"
            assert wsha == v1["config"]["weights_sha256"], "CIFAR-10 weights differ from cifar_pretrained_nodes.py"
        m = {"weights_sha256": wsha, "normalization": norm, "measured_acc": accs, "published_acc": spec["acc"]}
        if ds in meta:
            assert meta[ds] == m, f"{ds}: setup differs from the checkpointed session"
        meta[ds] = m
        ck.save()
        print(ds, json.dumps(m), flush=True)
        S = subset_matrix(spec["classes"] - 1) if spec["classes"] == 10 else None
        for budget in budgets:
            for start in range(0, n_images, CHUNK):
                key = f"{ds}_b{budget:g}_{start}"
                if key in units:
                    print(f"{key}: checkpointed, skipping", flush=True)
                    continue
                rec = run_unit(model, spec["norms"][norm], x_all[start:start + CHUNK], y_all[start:start + CHUNK],
                               budget, spec["classes"], S)
                if ds == "cifar10":
                    tie_in(rec, v1["units"][f"b{budget:g}_{start}"], key)
                units[key] = rec
                ck.save()
                print(f"unit {key}:", json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)}), flush=True)
                time.sleep(float(os.environ.get("IG_TEST_UNIT_PAUSE", "0")))   # kill window for the resume test
    expected = {f"{ds}_b{b:g}_{s}" for ds in DATASETS for b in budgets for s in range(0, n_images, CHUNK)}
    if not expected <= set(units):
        print(f"{len(expected - set(units))} units still to run (other dataset); output not written yet")
        return
    summ = {ds: {f"{b:g}": summarize(units, ds, b) for b in budgets} for ds in DATASETS}
    ck.results["summary"] = summ
    kill = any(v["cert_flipped"] or any(v["h1_prime"].values()) for d in summ.values() for v in d.values())
    c10, c100 = summ["cifar10"], summ["cifar100"]
    med = lambda s, f: (s[f] or {}).get("median", float("nan"))
    ck.results["verdicts"] = {
        "H1_soundness": "KILL" if kill else "PASS",
        "H2_cifar10_C_over_T_le_1.5": {b: med(v, "C_over_T_cert") <= 1.5 for b, v in c10.items()},
        "H3_cifar10_lecam_over_C_ge_5_at_15": med(c10["15"], "lecam_over_T_cert") / med(c10["15"], "C_over_T_cert") >= 5,
        "H4_cifar100": {"C_over_T_le_2.5": {b: med(v, "C_over_T_cert") <= 2.5 for b, v in c100.items()},
                        "lecam_over_T_ge_2_at_15": med(c100["15"], "lecam_over_T_cert") >= 2}}
    ck.finish(out_path, a.smoke)
    print(json.dumps({"summary": summ, "verdicts": ck.results["verdicts"]}, indent=1))
    assert not kill, "H1 KILL"


if __name__ == "__main__":
    main()
