"""CIFAR runner-up share: does the runner-up carry the mass outside the predicted class?

EXPERIMENT SPEC (binding; registered 2026-10-10 12:47:16, before this file existed; this
docstring copies it).

1. Claim served. The K > 2 transfer premise of the sharpness results, "the runner-up carries almost all of
   the mass outside the predicted class", which the article uses to read the CIFAR Le Cam factor.

2. Design. The cifar_pretrained_nodes.py model, normalization and evaluation set (cifar_pretrained_nodes.py: chenyaofo
   cifar10_resnet20, weights hash-checked; STOP unless the normalization reproduces 92.60% exactly and the
   evaluation set has n_eval = 9260). Share = p_(2) / (1 - p_(1)) at the identity (unrotated image),
   computed cancellation-free as exp(log p_(2) - log sum_(k != top) p_k); median, p10, p90. Plus the same
   share restricted to the images node-certified at +-15 deg (the cifar_pretrained_nodes.py 121-node Fisher-Rao ball test,
   recomputed with the released code path; STOP unless every chunk reproduces the released n_eval and
   node_cert, so the restriction is to exactly the released 6120 images).

3. H1 (two-sided): median share >= 0.9 -> the premise holds at the identity; <= 0.5 -> the premise fails
   (the K > 2 reading of the CIFAR factor is unsupported and the paper must say so); otherwise partial.
   Honest prior: >= 0.9. No informed analysis exists. The node-certified subset is reported the same way
   (descriptive).

4. Output: run/cifar_runnerup.json (smoke: run/cifar_runnerup.smoke.json, 200 images in chunks of 100,
   tied to the released smoke run/cifar_pretrained_nodes.smoke.json)
   {config, provenance, tie_in, units: {c<start>: {n_eval, node_cert, share, share_cert, seconds}},
   summary: {all: {n, median, p10, p90}, node_certified: {...}}, verdicts}.

5. Honesty. One public model; identity-only premise check (the transfer premise concerns the base point);
   reported whatever it shows. RESUMABLE: unit = 1000-image chunk (run_provenance.ArmCheckpoint), smoke
   and real outputs never share a file.

Run:  python cifar_runnerup.py [--smoke] [--force-restart]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_provenance as RP   # noqa: E402  (local copy first)
import cifar_pretrained_nodes as cpn   # noqa: E402  (the cifar_pretrained_nodes.py code path, imported unchanged)

OUT_DIR = os.path.join(HERE, "run")
BUDGET = 15.0


def runnerup_share(lp, c):
    """p_(2) / (1 - p_(1)) per row, with c the top class; log domain (no 1 - p cancellation)."""
    others = lp.masked_fill(torch.nn.functional.one_hot(c, lp.shape[-1]).bool(), float("-inf"))
    return (others.max(-1).values - torch.logsumexp(others, -1)).exp()


def quant(v):
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90))}


def reading(med):
    return "premise holds" if med >= 0.9 else "premise fails" if med <= 0.5 else "partial"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    a = ap.parse_args()
    out_path = RP.output_path(OUT_DIR, "cifar_runnerup", a.smoke)
    if os.path.exists(out_path) and not a.smoke:
        raise RuntimeError(f"{out_path} exists: rename it before a rerun")
    torch.manual_seed(0)
    wpath, wsha = cpn.fetch_weights()
    x_all, y_all = cpn.load_test_set()
    model = cpn.CifarResNet()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()
    rel_name = "cifar_pretrained_nodes.smoke.json" if a.smoke else "cifar_pretrained_nodes.json"
    with open(os.path.join(OUT_DIR, rel_name)) as f:
        rel = json.load(f)
    norm = rel["config"]["normalization"]
    if wsha != rel["config"]["weights_sha256"]:
        raise RuntimeError("weights differ from the released cifar_pretrained_nodes.py run -- STOP")
    correct = 0
    for i in range(0, len(x_all), 1000):
        with torch.no_grad():
            correct += int((model(cpn.normalize(x_all[i:i + 1000], norm)).argmax(-1) == y_all[i:i + 1000]).sum())
    if correct != round(cpn.PUBLISHED_ACC * len(x_all)):
        raise RuntimeError(f"normalization {norm} gives {correct}/{len(x_all)}, not 92.60% -- STOP")
    n_images, chunk = (200, 100) if a.smoke else (len(x_all), cpn.CHUNK)
    config = {"spec_id": "cifar_runnerup", "model": rel["config"]["model"], "weights_sha256": wsha, "normalization": norm,
              "budget_deg": BUDGET, "m_grid": cpn.M_GRID, "n_images": n_images, "chunk": chunk,
              "tie_in_source": rel_name,
              "registered": "2026-10-10 12:47:16, before any code", "smoke": a.smoke}
    ck = RP.ArmCheckpoint(RP.ckpt_path(OUT_DIR, "cifar_runnerup", a.smoke), config, a.force_restart)
    RP.attach_provenance(ck.results, __file__, extra_files=[os.path.join(HERE, "cifar_pretrained_nodes.py")])
    ck.results["tie_in"] = {"accuracy_correct": correct, "accuracy": correct / len(x_all)}
    units = ck.results.setdefault("units", {})
    thetas = np.linspace(-BUDGET, BUDGET, cpn.M_GRID)
    for start in range(0, n_images, chunk):
        key = f"c{start}"
        if key in units:
            continue
        t0 = time.time()
        xb, yb = x_all[start:start + chunk], y_all[start:start + chunk]
        lp0 = cpn.log_probs(model, xb, norm)
        keep = (lp0.argmax(-1) == yb).nonzero().flatten()
        xb, lp0 = xb[keep], lp0[keep]
        yhat = lp0.argmax(-1)
        share = runnerup_share(lp0, yhat)
        lpn = torch.stack([cpn.log_probs(model, cpn.rotate_batch(xb, float(t)), norm) for t in thetas], 1)
        R = torch.stack([cpn.chord_angle(lp0, lpn[:, j]) for j in range(cpn.M_GRID)], 1).max(1).values
        cert = R < cpn.boundary_delta(lp0)
        released = rel["units"][f"b{BUDGET:g}_{start}"]
        if int(len(keep)) != released["n_eval"] or int(cert.sum()) != released["node_cert"]:
            raise RuntimeError(f"chunk {start}: n_eval/node_cert {len(keep)}/{int(cert.sum())} differ from the "
                               f"released {released['n_eval']}/{released['node_cert']} -- STOP")
        units[key] = {"n_eval": int(len(keep)), "node_cert": int(cert.sum()), "share": share.tolist(),
                      "share_cert": share[cert].tolist(), "seconds": round(time.time() - t0, 1)}
        ck.save()
        print(f"unit {key}: n_eval {len(keep)}, node_cert {int(cert.sum())}, median share "
              f"{float(share.median()):.4f}, {units[key]['seconds']} s", flush=True)
    n_eval = sum(u["n_eval"] for u in units.values())
    n_cert = sum(u["node_cert"] for u in units.values())
    if not a.smoke and (n_eval != 9260 or n_cert != rel["summary"][f"{BUDGET:g}"]["node_cert"]):
        raise RuntimeError(f"totals {n_eval}/{n_cert} differ from the registered 9260 / released node_cert -- STOP")
    s_all = [v for u in units.values() for v in u["share"]]
    s_cert = [v for u in units.values() for v in u["share_cert"]]
    summ = {"all": quant(s_all), "node_certified": quant(s_cert)}
    ck.results["summary"] = summ
    ck.results["verdicts"] = {"H1_median_share": summ["all"]["median"], "H1_reading": reading(summ["all"]["median"]),
                              "H1_prior_met": bool(summ["all"]["median"] >= 0.9),
                              "node_certified_reading": reading(summ["node_certified"]["median"])}
    ck.finish(out_path, a.smoke)
    print("VERDICTS", json.dumps(ck.results["verdicts"]), json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
