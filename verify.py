#!/usr/bin/env python
"""
Verify every manuscript claim encoded in paper_values.json against the JSON
outputs written by the experiments. Run from code/:

    python verify.py            # all experiments
    python verify.py e1 e2 ...  # selected experiments (+ 'misc')

Exits 0 when every claim checks out, 2 on any FAIL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load(name):
    with (RESULTS / name).open() as f:
        return json.load(f)


def check(key, op, value, tol, got, load, dataset=None):
    """Return (ok, msg)."""
    v = resolve(got, key)
    if v is None:
        return False, f"{key}: MISSING (dataset={dataset})"
    if op == "eq":
        ok = v == value
        if isinstance(value, bool):
            ok = bool(v) == value
        return ok, f"{key}={v} vs expected {value}"
    if op == "approx":
        if isinstance(value, list):
            tols = tol if isinstance(tol, list) else [tol] * len(value)
            ok = all(abs(a - b) <= t for a, b, t in zip(v, value, tols))
            return ok, f"{key}={[round(x, 4) for x in v]} vs {value}"
        ok = abs(v - value) <= tol
        return ok, f"{key}={v:.6g} vs {value} \u00b1 {tol}"
    if op == "approx_pct":
        return abs(v * 100 - value) <= tol, f"{key}={v*100:.1f}% vs {value}% \u00b1 {tol}"
    if op == "lt":
        return v < value, f"{key}={v:.6g} vs < {value}"
    if op == "gt":
        return v > value, f"{key}={v:.6g} vs > {value}"
    if op == "range_in":
        lo, hi = value
        ok = lo - tol <= v <= hi + tol if isinstance(v, float) else all(lo <= x <= hi for x in v)
        return ok, f"{key}={v} in [{lo}, {hi}]"
    if op == "all_approx":
        return all(abs(x - value) <= tol for x in v), f"{key} all \u2264 {value} \u00b1 {tol}"
    return False, f"{key}: unknown op {op}"


def resolve(got, key):
    """Dotted key path into a loaded JSON doc, greedily re-joining segments
    so numeric keys like "0.9" survive the "." split."""
    segs = key.split(".")
    node = got
    i = 0
    while i < len(segs):
        found = None
        for j in range(i, len(segs)):
            cand = ".".join(segs[i:j + 1])
            if isinstance(node, dict) and cand in node:
                found = (cand, j)
                break
        if found is None:
            return None
        cand, j = found
        node = node[cand]
        i = j + 1
    return node


def derive_ci(records, method, ef, n_bootstrap=1000, seed=542):
    """Percentile-bootstrap 95% CI of mean Jaccard@3 over archived per-point,
    per-direction records (mirrors fig09_ci_stability.py). Returns (mean, lo, hi)."""
    rng = np.random.default_rng(seed)
    by_point = {}
    for r in records:
        if r["method"] == method and r["eps_frac"] == ef:
            by_point.setdefault(r["point_idx"], []).append(r["top3_jaccard"])
    if not by_point:
        return (float("nan"),) * 3
    vals = np.asarray([np.mean(v) for v in by_point.values()])
    boots = np.array([np.mean(rng.choice(vals, len(vals), replace=True))
                      for _ in range(n_bootstrap)])
    return (float(np.mean(vals)),
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


def main():
    spec = json.loads((ROOT / "paper_values.json").read_text())
    exp_spec = spec["experiments"]
    sel = set(sys.argv[1:]) if len(sys.argv) > 1 else set(exp_spec)
    total = fails = 0
    for exp, cs in exp_spec.items():
        if exp not in sel:
            continue
        title = {"e1": "E1 synthetic radius", "e2": "E2 Adult stability + CIs",
                 "e3_mechanisms": "E3 mechanism controls",
                 "e3_replication": "E3 replication (Table 8)",
                 "e3b_budget": "E3b' cross-dataset budget sweep",
                 "e3d_facet": "E3d facet extent + magnitude metrics + floors",
                 "e3e_logit": "E3e logit-target control",
                 "e3e_prob": "E3e matched probability-target baseline",
                 "e3f_multiseed": "E3f multi-seed replication",
                 "e3f_multiseed_grad": "E3f multi-seed replication (IG + SmoothGrad)",
                 "misc_metrics": "runtimes + memory",
                 "table5_radius_full": "Table 5 Adult radii (full test split)",
                 "table7_radius_stats": "Table 7 escape-radius stats (all datasets)",
                 "table7_german": "Table 7 German radius stats",
                 "table7_diabetes": "Table 7 Diabetes radius stats",
                 "table7_compas": "Table 7 COMPAS radius stats",
                 "e3f_adult_103col": "E3f Adult rerun (frozen 103-column layout)",
                 "e2_smoothgrad_containment": "SmoothGrad noise containment (E2 subset)"}[exp]
        print(f"\n== {title}")
        if "file" in cs:
            got = load(cs["file"])
        if "files" in cs:
            got = None
        for claim in cs["claims"]:
            total += 1
            if "table_row" in claim:
                row, ef, key = claim["table_row"], claim["eps"], claim["key"]
                ds, cohort, method = row["dataset"], row["cohort"], row["method"]
                doc = load(cs["files"][ds])
                agg_key = f"{cohort}__{method}__eps{ef}__{key}"
                v = doc["agg_summary"].get(agg_key)
                if v is None:
                    fails += 1
                    print(f"  [FAIL] {ds} {cohort}/{method} {agg_key}: MISSING")
                    continue
                if claim["op"] == "eq":
                    ok = v == claim["value"]
                elif claim["op"] == "approx":
                    ok = abs(v - claim["value"]) <= claim["tol"]
                else:
                    ok = False
                if ok:
                    print(f"  [OK]   {ds} {cohort:5s}/{method:9s} @{ef} = {v:.3f}")
                else:
                    fails += 1
                    print(f"  [FAIL] {ds} {cohort}/{method} @{ef} {agg_key} = {v:.3f} "
                          f"vs {claim['value']} \u00b1 {claim.get('tol', 0)}  ({claim.get('cite','')})")
                continue
            if "sampling_region" in claim:
                ds, method = claim["sampling_region"]["dataset"], claim["sampling_region"]["method"]
                doc = load(cs["files"][ds])
                s = doc["agg_summary"][f"std__{method}__eps0.9__perpt_jaccard_top3"]
                i = doc["agg_summary"][f"inaip__{method}__eps0.9__perpt_jaccard_top3"]
                ok = i - s >= claim["tol"] and i > 0.85
                if ok:
                    print(f"  [OK]   {ds} {method}: inaip {i:.3f} > std {s:.3f}")
                else:
                    fails += 1
                    print(f"  [FAIL] {ds} {method} sampling-region: std {s:.3f} -> inaip {i:.3f}")
                total += 1
                continue
            if "inaip_kshap_below_std" in claim:
                ok = True
                for ds in claim["inaip_kshap_below_std"]["datasets"]:
                    doc = load(cs["files"][ds])
                    s = doc["agg_summary"][f"std__kshap__eps0.9__perpt_jaccard_top3"]
                    i = doc["agg_summary"][f"inaip__kshap__eps0.9__perpt_jaccard_top3"]
                    if not (i < s):
                        ok = False
                        fails += 1
                        print(f"  [FAIL] inaip KernelSHAP < std on {ds}: inaip {i:.3f} "
                              f"vs std {s:.3f}")
                total += 1
                if ok:
                    print("  [OK]   inaip KernelSHAP below std on all datasets")
                continue
            if claim.get("key") == "logit_gate_max":
                doc = got
                vals = [doc["datasets"][ds]["logit_check_max_diff"] for ds in doc["datasets"]]
                ok = all(v < claim["value"] for v in vals)
                print((" [OK]" if ok else " [FAIL]")
                      + f"  logit gate max|sigmoid-p1| = {max(vals):.2e} < {claim['value']:g}")
                total += 1
                fails += (not ok)
                continue
            if claim.get("key") in ("std.kshap.j3_mean", "std.lime.j3_mean",
                                "inaip.kshap.j3_mean", "inaip.lime.j3_mean"):
                cohort, method, metric = claim["key"].split(".")
                v = [got["datasets"][ds]["agg"][f"{cohort}__{method}__{metric}"]
                     for ds in ("compas", "german", "diabetes", "adult")]
                ok = all(abs(a - b) <= t for a, b, t in zip(v, claim["value"], claim["tol"]))
                if ok:
                    print(f"  [OK]   {claim['key']} = {[round(x, 3) for x in v]}")
                else:
                    fails += 1
                    print(f"  [FAIL] {claim['key']}: {[round(x, 3) for x in v]} vs "
                          f"{claim['value']}  ({claim.get('cite', '')})")
                total += 1
                continue
            if claim.get("key") == "seed42_reproduces_acc":
                arts = json.loads((ROOT / "data" / "artifacts").glob("*_summary.json").__class__ and
                                  (ROOT / "data" / "artifacts" / "adult_summary.json").read_text())
                ok = True
                for ds, doc_ds in got["datasets"].items():
                    acc42 = doc_ds["per_seed"][0]["test_acc"]
                    want = json.loads((ROOT / "data" / "artifacts" / f"{ds}_summary.json").read_text())["test_acc"]
                    if abs(acc42 - want) > 1e-9:
                        ok = False
                        fails += 1
                        print(f"  [FAIL] seed-42 {ds} acc {acc42:.4f} != archived {want:.4f}")
                total += 1
                if ok:
                    print("  [OK]   seed-42 reproduces archived test accuracies on all 4 datasets")
                continue
            if claim.get("key", "").startswith("across."):
                metric = claim["key"][len("across."):]
                v = [got["datasets"][ds]["across_seeds"][metric]["median"] for ds in
                     ("compas", "german", "diabetes", "adult")]
                # compare at the paper's print precision (2 decimals, unless the
                # claim specifies finer "prec"): the paper prints median (IQR)
                # rounded, so verify rounded values
                prec = claim.get("prec", 2)
                ok = all(abs(round(a, prec) - b) <= t for a, b, t in zip(v, claim["value"], claim["tol"]))
                iqr = claim.get("iqr")
                extra = ""
                if iqr and ok:
                    for k, ds in enumerate(("compas", "german", "diabetes", "adult")):
                        got_iqr = got["datasets"][ds]["across_seeds"][metric]["iqr"]
                        if not (got_iqr[0] - 10 ** (-prec) / 2 <= claim["value"][k] <= got_iqr[1] + 10 ** (-prec) / 2):
                            ok = False
                            fails += 1
                            print(f"  [FAIL] {metric} {ds}: paper median {claim['value'][k]} "
                                  f"outside computed IQR {got_iqr}")
                        if not ([round(x, prec) for x in got_iqr] == iqr[k]):
                            ok = False
                            fails += 1
                            print(f"  [FAIL] {metric} {ds}: IQR {[round(x,3) for x in got_iqr]} "
                                  f"vs paper {iqr[k]}")
                if ok:
                    print(f"  [OK]   {metric} medians = {[round(x,3) for x in v]}"
                          + ("  (medians + printed IQRs match)" if iqr else ""))
                else:
                    print(f"  [FAIL] {claim['key']}: {v} vs {claim['value']}  ({claim.get('cite','')})")
                total += 1
                continue
            if "radius_scale" in claim:
                rc = claim["radius_scale"]
                doc = load(cs["files"][rc["dataset"]])
                v = doc.get(rc["attr"])
                if v is None:
                    fails += 1
                    total += 1
                    print(f"  [FAIL] radius_scale {rc['dataset']} {rc['attr']}: MISSING")
                    continue
                ok = (v < rc["value"]) if rc["op"] == "lt" else (v > rc["value"])
                total += 1
                fails += (not ok)
                print(f"  [{'OK' if ok else 'FAIL'}]   {rc['dataset']} {rc['attr']} "
                      f"= {v:.4f} {'<' if rc['op']=='lt' else '>'} {rc['value']}  "
                      f"({claim.get('cite','')})")
                continue
            if "radius_scale_full" in claim:
                # Table 5 statistics recomputed from the full-test-set radii
                # artifact (data/adult_model/radii.json, n=6033).
                rc = claim["radius_scale_full"]
                doc = json.loads((ROOT / "data" / "adult_model" / "radii.json").read_text())
                radii = np.asarray(doc["radii"])
                sb = doc["sigma_bar"]
                r = radii[radii >= 1e-5] / sb
                stats = {"n": len(r), "n_total": len(radii),
                         "median": float(np.median(r)),
                         "p25": float(np.percentile(r, 25)),
                         "p75": float(np.percentile(r, 75)),
                         "p95": float(np.percentile(r, 95)),
                         "frac_lt_1": float(np.mean(r < 1.0))}
                v = stats[rc["attr"]]
                if rc["op"] == "approx":
                    ok = abs(v - rc["value"]) <= rc.get("tol", 0)
                elif rc["op"] == "eq":
                    ok = v == rc["value"]
                else:
                    ok = (v < rc["value"]) if rc["op"] == "lt" else (v > rc["value"])
                total += 1
                fails += (not ok)
                print(f"  [{'OK' if ok else 'FAIL'}]   table5.adult.{rc['attr']} = {v:.4f} "
                      f"{rc['op']} {rc['value']}  ({claim.get('cite','')})")
                continue
            if "runtime.autograd_ratio" in claim["key"]:
                t = got["runtime"]["autograd_ms_med"] / got["runtime"]["streaming_ms_med"]
                v, op, value = t, claim["op"], claim["value"]
                ok = v > value
                print((" [OK]" if ok else " [FAIL]") + f"  autograd/streaming = {v:.2f}x "
                      f"({got['runtime']['autograd_ms_med']:.3f}/{got['runtime']['streaming_ms_med']:.3f} ms)")
                total += 1
                fails += (not ok)
                continue
            if "e2_ci.grad_ci_degenerate" in claim["key"]:
                m, lo, hi = derive_ci(got["records"], "streaming", 0.9)
                ok = abs(m - 1.0) < 1e-9 and abs(lo - 1.0) < 1e-9 and abs(hi - 1.0) < 1e-9
                print((" [OK]" if ok else " [FAIL]")
                      + f"  streaming CI = [{lo:.3f}, {hi:.3f}] degenerate at 1.0")
                total += 1
                fails += (not ok)
                continue
            if "e2_ci.kshap_lime_sep" in claim["key"]:
                k = derive_ci(got["records"], "ks", 0.9)
                l = derive_ci(got["records"], "lime", 0.9)
                ok = k[2] < l[1]
                print((" [OK]" if ok else " [FAIL]")
                      + f"  KS CI [{k[1]:.3f}, {k[2]:.3f}] < LIME CI [{l[1]:.3f}, {l[2]:.3f}] @0.9")
                total += 1
                fails += (not ok)
                continue
            if "streaming.flat_leq_0.9" in claim["key"]:
                vals = [got["jaccard"]["streaming"][str(ef)] for ef in (0.1, 0.5, 0.9)]
                ok = all(abs(x - 1.0) <= claim["tol"] for x in vals)
                print((" [OK]" if ok else " [FAIL]") + f"  streaming @ {{0.1,0.5,0.9}} = {[round(x,3) for x in vals]}")
                total += 1
                fails += (not ok)
                continue
            if "l1_toggle_similar" in claim["key"]:
                d, n = got["default_median"], got["noff_median"]
                ok = abs(d - n) <= claim["tol"]
                print((" [OK]" if ok else " [FAIL]") + f"  l1 default {d:.3f} vs l1-off {n:.3f}")
                total += 1
                fails += (not ok)
                continue
            ok, msg = check(claim["key"], claim["op"], claim["value"],
                            claim.get("tol", 0), got, load)
            # generic path (single-file experiments)
            if ok:
                print(f"  [OK]   {claim['key']} ({msg})")
            else:
                fails += 1
                print(f"  [FAIL] {claim['key']}: {msg}  ({claim.get('cite', '')})")
    print(f"\n{total - fails}/{total} claims passed")
    return 2 if fails else 0


if __name__ == "__main__":
    sys.exit(main())