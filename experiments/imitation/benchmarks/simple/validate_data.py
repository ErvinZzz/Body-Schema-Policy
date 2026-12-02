#!/usr/bin/env python
"""LeRobot-dataset sanity validator for G1 SIMPLE training sets.

A stats file copied from a different dataset corrupts the normalizer, trains
to healthy losses, and silently scores 0 closed-loop. This script checks
meta/stats_psi0.json and the episode contents against each other.

Run BEFORE training on any newly staged, downloaded, or constructed dataset:

    python -m experiments.imitation.benchmarks.simple.validate_data <dataset_root> [--write-fixed]

Checks (exit 1 on any FAIL):
  1. info.json total_episodes/total_frames vs actual parquet contents
  2. stats_psi0.json mean/std/min/max vs values recomputed from the data
  3. Per-episode torso semantics, accepting either of SIMPLE's two declared
     converter contracts:
       - motion-planning: states[:, 28:31] is row-aligned command history
       - Sonic/teleop: states[:, 28:31] is current measured waist and
         observation.prev_torso_rpy is its one-step history
     Datasets mixing both meanings fail.
  4. near-zero-variance state dims (normalization gain hazard: dims with
     range ~1e-5 normalize with gain ~1e5 and rail-saturate on any drift)
  5. stats-file duplication across sibling datasets (md5), the signature of a
     copied stats file

--write-fixed regenerates meta/stats_psi0.json (and info.json counts) from the
actual data, backing up the originals as *.pre_fix_backup. Do not run it on a
dataset whose trained checkpoints are still being compared: the dataset
fingerprint and normalizer of those checkpoints change.
If episode-level torso semantics fail, --write-fixed is refused because
recomputing statistics cannot repair corrupt, misaligned, or mixed-semantics
samples.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

from experiments.imitation.benchmarks.simple.data import (
    TORSO_CONTRACT_AMBIGUOUS,
    TORSO_CONTRACT_COMMAND_HISTORY,
    TORSO_CONTRACT_SONIC_CURRENT_WAIST,
    classify_torso_rpy_episode,
)


PREV_TORSO_RPY_COLUMN = "observation.prev_torso_rpy"
LEG_JOINTS_COLUMN = "observation.leg_joints"
SEMANTIC_RTOL = 1e-6
SEMANTIC_ATOL = 1e-6


TORSO_MODE_LABELS = {
    TORSO_CONTRACT_COMMAND_HISTORY: "command-history",
    TORSO_CONTRACT_SONIC_CURRENT_WAIST: "Sonic measured-waist",
    TORSO_CONTRACT_AMBIGUOUS: "ambiguous (satisfies both)",
    None: "invalid",
}


def load_columns(root, columns):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
    if not files:
        sys.exit(f"FAIL: no parquet files under {root}/data/chunk-*/")
    out = {c: [] for c in columns}
    for f in files:
        available = pq.read_schema(f).names
        cols = [c for c in columns if c in available]
        t = pq.read_table(f, columns=cols)
        for c in cols:
            arr = t[c].to_numpy(zero_copy_only=False)
            if arr.dtype == object:  # list column -> (T, D)
                arr = np.stack(arr)
            out[c].append(np.asarray(arr, dtype=np.float64))
    return files, {c: np.concatenate(v) for c, v in out.items() if v}


def recompute_stats(a):
    a2 = a if a.ndim == 2 else a[:, None]
    s = {
        "mean": a2.mean(0), "std": a2.std(0),
        "min": a2.min(0), "max": a2.max(0),
        "q01": np.quantile(a2, 0.01, 0), "q99": np.quantile(a2, 0.99, 0),
    }
    if a.ndim == 1:
        s = {k: v[:1] for k, v in s.items()}
    return {k: v.tolist() for k, v in s.items()}


def audit_torso_contracts(files, *, rtol=SEMANTIC_RTOL, atol=SEMANTIC_ATOL):
    """Classify each parquet independently under the two SIMPLE torso contracts.

    Episode boundaries are load-bearing: concatenating episodes would make the
    Sonic lag check compare the last waist sample of one rollout with the first
    sample of the next.  Read failures and missing required columns are returned
    as invalid episode diagnostics so this training gate fails closed.
    """
    import pyarrow.parquet as pq

    modes = {
        TORSO_CONTRACT_COMMAND_HISTORY: [],
        TORSO_CONTRACT_SONIC_CURRENT_WAIST: [],
        TORSO_CONTRACT_AMBIGUOUS: [],
        None: [],
    }
    results = []
    required = ["states", PREV_TORSO_RPY_COLUMN]
    for path in files:
        try:
            available = pq.read_schema(path).names
            columns = required + ([LEG_JOINTS_COLUMN]
                                  if LEG_JOINTS_COLUMN in available else [])
            table = pq.read_table(path, columns=columns)
            arrays = {}
            for column in columns:
                values = table[column].to_numpy(zero_copy_only=False)
                if values.dtype == object:
                    values = np.stack(values)
                arrays[column] = np.asarray(values, dtype=np.float64)
            result = classify_torso_rpy_episode(
                arrays["states"],
                arrays[PREV_TORSO_RPY_COLUMN],
                arrays.get(LEG_JOINTS_COLUMN),
                rtol=rtol,
                atol=atol,
            )
        except Exception as exc:
            # A malformed/missing parquet contract is a data failure, not a
            # validator crash. Keep the path in the durable diagnostic.
            result = None
            diagnostic = f"could not read required torso columns: {exc}"
            mode = None
            rows = None
        else:
            diagnostic = result.diagnostic
            mode = result.mode if result.valid else None
            rows = result.counts.rows
        modes[mode].append(path)
        results.append({
            "path": path,
            "mode": mode,
            "valid": result is not None and result.valid,
            "rows": rows,
            "diagnostic": diagnostic,
            "result": result,
        })
    return modes, results


def torso_contract_summary(modes, results):
    """Stable human-readable episode/row counts for validator logs."""
    parts = []
    for mode in (
            TORSO_CONTRACT_COMMAND_HISTORY,
            TORSO_CONTRACT_SONIC_CURRENT_WAIST,
            TORSO_CONTRACT_AMBIGUOUS,
            None):
        selected = [record for record in results if record["mode"] == mode]
        known_rows = [record["rows"] for record in selected if record["rows"] is not None]
        rows = str(sum(known_rows)) if len(known_rows) == len(selected) else "unknown"
        parts.append(
            f"{TORSO_MODE_LABELS[mode]}={len(selected)} episodes/{rows} rows")
    return "; ".join(parts)


def aggregate_torso_mismatches(records):
    """Sum classifier diagnostics without treating the unselected mode as an error."""
    classified = [record["result"] for record in records
                  if record["result"] is not None]

    def total(field):
        return sum(getattr(result.counts, field) or 0 for result in classified)

    return {
        "classified": len(classified),
        "sonic_available": sum(
            result.counts.sonic_waist_bad_rows is not None for result in classified),
        "command_rows": total("command_bad_rows"),
        "command_values": total("command_bad_values"),
        "sonic_waist_rows": total("sonic_waist_bad_rows"),
        "sonic_waist_values": total("sonic_waist_bad_values"),
        "sonic_lag_rows": total("sonic_lag_bad_rows"),
        "sonic_lag_values": total("sonic_lag_bad_values"),
        "sonic_initial_rows": total("sonic_initial_bad_rows"),
        "sonic_initial_values": total("sonic_initial_bad_values"),
    }


def nonfinite_error(name, values):
    """Return a row/dimension diagnostic for NaN/Inf data, else ``None``."""
    values = np.asarray(values)
    finite = np.isfinite(values)
    if finite.all():
        return None
    bad = np.argwhere(~finite)
    index = tuple(int(v) for v in bad[0])
    return (
        f"{name} contains {len(bad)} non-finite values; first at index "
        f"{index}: {values[index]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--write-fixed", action="store_true",
                    help="regenerate stats_psi0.json + info.json counts from data (backs up originals)")
    ap.add_argument("--rtol", type=float, default=1e-6,
                    help="relative numerical tolerance for stored min/max bounds")
    ap.add_argument("--atol", type=float, default=1e-6,
                    help="absolute numerical tolerance for stored min/max bounds")
    args = ap.parse_args()
    root = args.root.rstrip("/")
    name = os.path.basename(root)
    failures = []
    semantic_failures = []
    nonfinite_failures = []

    info_p = os.path.join(root, "meta", "info.json")
    stats_p = os.path.join(root, "meta", "stats_psi0.json")
    info = json.load(open(info_p))
    stats = json.load(open(stats_p))

    # ---- 1. counts ----
    stats_columns = list(stats.keys())
    requested_columns = list(dict.fromkeys(
        stats_columns + [PREV_TORSO_RPY_COLUMN, LEG_JOINTS_COLUMN]))
    files, data = load_columns(root, requested_columns)
    n_eps, n_frames = len(files), len(next(iter(data.values())))
    for k, actual in (("total_episodes", n_eps), ("total_frames", n_frames)):
        claimed = info.get(k)
        ok = claimed == actual
        print(f"[{'ok' if ok else 'FAIL'}] info.json {k}: claimed={claimed} actual={actual}")
        if not ok:
            failures.append(f"info.json {k} stale ({claimed} != {actual})")

    # ---- 2. stats vs data ----
    # Severity follows what the normalizer consumes (Normalizer: bounds
    # min/max -> [-1,1]; mean/std are recorded but not used):
    #   FAIL: stored bounds NARROWER than the data (silent train-time clipping
    #         and label corruption) or shape mismatch.
    #   warn: bounds wider than data (harmless slack; the released MP states have
    #         ~4e-3 slack), mean/std deviations (the release aggregates
    #         per episode).
    for key in ("states", "action"):
        if key not in data:
            continue
        finite_error = nonfinite_error(key, data[key])
        if finite_error is not None:
            nonfinite_failures.append(finite_error)
            failures.append(finite_error)
            print(f"[FAIL] {finite_error}")
            continue
        rec = recompute_stats(data[key])
        rng = np.asarray(rec["max"], np.float64) - np.asarray(rec["min"], np.float64)
        scale = np.maximum(rng, 1e-6)
        for field in ("min", "max"):
            stored = np.asarray(stats[key][field], dtype=np.float64)
            fresh = np.asarray(rec[field], dtype=np.float64)
            if stored.shape != fresh.shape:
                failures.append(f"{key}.{field} shape {stored.shape} != data {fresh.shape}")
                print(f"[FAIL] stats {key}.{field}: shape mismatch")
                continue
            tolerance = args.atol + args.rtol * np.maximum(np.abs(stored), np.abs(fresh))
            magnitude = ((fresh - stored) if field == "max" else (stored - fresh))
            bad = magnitude > tolerance
            # Keep the wider-bound diagnostic at 1% of observed range: slack is
            # harmless and common in official aggregated statistics.
            slack = (-magnitude) / scale > 0.01
            if bad.any():
                i = int(np.argmax(np.where(bad, magnitude, -np.inf)))
                failures.append(f"{key}.{field}: bounds NARROWER than data on {int(bad.sum())}/{len(bad)} "
                                f"dims -> silent clipping (worst dim {i}: stored {stored[i]:.6g} vs data {fresh[i]:.6g})")
                print(f"[FAIL] stats {key}.{field}: narrower than data on {int(bad.sum())} dims "
                      f"(worst dim {i}: {stored[i]:.6g} vs {fresh[i]:.6g}) — normalizer will CLIP/corrupt")
            elif slack.any():
                print(f"[warn] stats {key}.{field}: wider than data on {int(slack.sum())} dims (harmless slack)")
            else:
                print(f"[ok] stats {key}.{field} consistent with data")
        for field in ("mean", "std"):
            stored = np.asarray(stats[key][field], dtype=np.float64)
            fresh = np.asarray(rec[field], dtype=np.float64)
            if stored.shape != fresh.shape:
                failures.append(f"{key}.{field} shape {stored.shape} != data {fresh.shape}")
                continue
            d = np.abs(stored - fresh) / scale
            if (d > 0.05).any():
                i = int(np.argmax(d))
                print(f"[warn] stats {key}.{field} deviates from per-frame recompute on "
                      f"{int((d > 0.05).sum())} dims (worst dim {i}: {stored[i]:.4g} vs {fresh[i]:.4g}); "
                      f"the normalizer does not use it")

    # ---- 3. per-episode torso semantics ----
    torso_modes, torso_results = audit_torso_contracts(
        files, rtol=SEMANTIC_RTOL, atol=SEMANTIC_ATOL)
    print(f"[info] torso RPY contracts: {torso_contract_summary(torso_modes, torso_results)}")
    all_mismatches = aggregate_torso_mismatches(torso_results)
    print(
        "[info] alternative-contract mismatch totals "
        "(mismatches in an unselected contract are expected): "
        f"command-history={all_mismatches['command_rows']} rows/"
        f"{all_mismatches['command_values']} values; Sonic measured-waist="
        f"{all_mismatches['sonic_waist_rows']} rows/"
        f"{all_mismatches['sonic_waist_values']} values; Sonic lag="
        f"{all_mismatches['sonic_lag_rows']} rows/"
        f"{all_mismatches['sonic_lag_values']} values "
        f"(Sonic observable in {all_mismatches['sonic_available']}/"
        f"{all_mismatches['classified']} classified episodes)")
    sonic_records = [
        record for record in torso_results
        if record["valid"] and record["mode"] in (
            TORSO_CONTRACT_SONIC_CURRENT_WAIST,
            TORSO_CONTRACT_AMBIGUOUS,
        )
    ]
    if sonic_records:
        sonic_provenance = aggregate_torso_mismatches(sonic_records)
        print(
            "[info] Sonic initial-history provenance: nonzero="
            f"{sonic_provenance['sonic_initial_rows']} episodes/"
            f"{sonic_provenance['sonic_initial_values']} values; informational only "
            "(the first previous-waist sample may come from the replay prefix)")

    invalid = [record for record in torso_results if not record["valid"]]
    if invalid:
        invalid_mismatches = aggregate_torso_mismatches(invalid)
        unreadable = len(invalid) - invalid_mismatches["classified"]
        failure = (
            f"{len(invalid)} invalid torso-contract episodes: aggregate "
            f"command-history mismatches={invalid_mismatches['command_rows']} rows/"
            f"{invalid_mismatches['command_values']} values; Sonic measured-waist "
            f"mismatches={invalid_mismatches['sonic_waist_rows']} rows/"
            f"{invalid_mismatches['sonic_waist_values']} values; Sonic lag "
            f"mismatches={invalid_mismatches['sonic_lag_rows']} rows/"
            f"{invalid_mismatches['sonic_lag_values']} values")
        if unreadable:
            failure += f"; {unreadable} episodes could not be read/classified"
        semantic_failures.append(failure)
        print(f"[FAIL] torso RPY semantic contract: {failure}")
        for record in invalid[:5]:
            print(f"       {record['path']}: {record['diagnostic']}")
        if len(invalid) > 5:
            print(f"       ... {len(invalid) - 5} additional invalid episodes")

    has_command = bool(torso_modes[TORSO_CONTRACT_COMMAND_HISTORY])
    has_sonic = bool(torso_modes[TORSO_CONTRACT_SONIC_CURRENT_WAIST])
    if has_command and has_sonic:
        mixed_message = (
            "mixed torso contracts: states[:,28:31] means previous commanded torso "
            f"in {len(torso_modes[TORSO_CONTRACT_COMMAND_HISTORY])} episodes but current "
            "measured waist in "
            f"{len(torso_modes[TORSO_CONTRACT_SONIC_CURRENT_WAIST])} episodes. "
            "This is a heterogeneous conditioning variable, not one interchangeable "
            "schema; keep the task families separate")
        semantic_failures.append(mixed_message)
        print(f"[FAIL] {mixed_message}")

    if not invalid and not (has_command and has_sonic):
        print("[ok] every parquet episode satisfies a declared torso RPY contract")

    failures.extend(semantic_failures)

    # ---- 4. degenerate dims ----
    if "states" in data:
        rng = data["states"].max(0) - data["states"].min(0)
        tiny = np.where((rng > 0) & (rng < 1e-4))[0]
        if len(tiny):
            print(f"[warn] near-zero-range state dims {tiny.tolist()} (range < 1e-4): "
                  f"normalization gain > 1e4 — any off-manifold drift rail-saturates these. "
                  f"Consider adding to the ill-dim set.")

    # ---- 5. sibling stats duplication ----
    my_md5 = hashlib.md5(open(stats_p, "rb").read()).hexdigest()
    for sib in sorted(glob.glob(os.path.join(os.path.dirname(root), "*", "meta", "stats_psi0.json"))):
        if os.path.dirname(os.path.dirname(sib)) == root:
            continue
        if hashlib.md5(open(sib, "rb").read()).hexdigest() == my_md5:
            sib_name = os.path.basename(os.path.dirname(os.path.dirname(sib)))
            failures.append(f"stats_psi0.json is byte-identical to {sib_name}'s — "
                            f"almost certainly a copied, not computed, stats file")
            print(f"[FAIL] stats file md5-identical to sibling dataset {sib_name}")

    # ---- fix ----
    if args.write_fixed and (semantic_failures or nonfinite_failures):
        print(
            "[REFUSE] --write-fixed cannot repair row-level semantic corruption "
            "or non-finite samples. "
            "No files were changed. Fix the source conversion, rebuild the dataset, "
            "then rerun this validator."
        )
    elif args.write_fixed and failures:
        os.rename(stats_p, stats_p + ".pre_fix_backup")
        os.rename(info_p, info_p + ".pre_fix_backup")
        fixed = {k: recompute_stats(data[k]) for k in stats_columns if k in data}
        json.dump(fixed, open(stats_p, "w"))
        info["total_episodes"], info["total_frames"] = n_eps, n_frames
        json.dump(info, open(info_p, "w"), indent=2)
        print(f"[fixed] regenerated {stats_p} and info counts "
              f"(originals -> *.pre_fix_backup). RE-RUN this validator to confirm.")

    print(f"\n{name}: {'PASS' if not failures else 'FAIL — ' + '; '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
