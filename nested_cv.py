#!/usr/bin/env python3
"""Run random and grouped cross-validation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from censored_utils import load_npz, stratified_split
from config import Config
from eval_protocols import (
    aggregate, groups_from_metadata, pooled_metrics_from_folds, summarize_groups,
)
from train_final import prediction_rows, train_one_run, write_csv

CLASS_NAMES = {3: ["strong", "moderate", "weak"],
               4: ["strong", "medium", "weak", "no_bind"]}

REPORT = ("r2_obs", "rmse_obs", "mae_obs", "c_index", "interval_mae",
          "accuracy", "f1_macro", "ece_tempscaled")

PROTOCOLS = ("species", "variant", "double", "random")


def get_logger(path: Path) -> logging.Logger:
    lg = logging.getLogger("nested_cv")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def assign_folds(groups: np.ndarray, k: int, seed: int) -> Dict[str, int]:
    """Spread groups over k folds, largest first into the lightest fold, so the folds carry a comparable number of pairs. Leave-one-group-out would give."""
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(k, dtype=int)
    fold: Dict[str, int] = {}
    for i in order:
        f = int(np.argmin(load))
        fold[str(uniq[i])] = f
        load[f] += int(counts[i])
    return fold


def pair_folds(groups: np.ndarray, fold_map: Dict[str, int]) -> np.ndarray:
    return np.array([fold_map[str(g)] for g in groups])


def group_val_split(train_all: np.ndarray, groups: np.ndarray,
                    frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray, str]:
    """Group-disjoint validation carved from the training side."""
    rng = np.random.default_rng(seed)
    g_train = np.unique(groups[train_all])
    rng.shuffle(g_train)
    n_val = max(1, int(round(frac * len(g_train))))
    vg = set(g_train[:n_val].tolist())
    is_val = np.array([str(g) in vg for g in groups[train_all]], bool)
    tr, va = train_all[~is_val], train_all[is_val]
    if len(va) >= 20 and len(tr) >= 100:
        return tr, va, "group"
    perm = rng.permutation(train_all)
    nv = max(1, int(round(frac * len(perm))))
    return perm[nv:], perm[:nv], "random_fallback"


def make_splits(protocol: str, rep: int, args, y: np.ndarray,
                sp: np.ndarray, ln: np.ndarray) -> List[Dict]:
    """One entry per outer fold: test pairs, training pairs, held-out groups."""
    seed = args.seed + rep
    k = args.folds
    out: List[Dict] = []

    if protocol == "random":
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for f, (tr_all, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append(dict(fold=f, test=te, train_all=tr_all, held=[],
                            held_variant=None, excluded=0, val_groups=None))
        return out

    if protocol in ("species", "variant"):
        groups = sp if protocol == "species" else ln
        fmap = assign_folds(groups, k, seed)
        pf = pair_folds(groups, fmap)
        for f in range(k):
            out.append(dict(
                fold=f,
                test=np.where(pf == f)[0],
                train_all=np.where(pf != f)[0],
                held=sorted(g for g, v in fmap.items() if v == f),
                held_variant=None,
                excluded=0,
                # Keep held-out groups out of validation.
                val_groups=ln if protocol == "species" else sp,
            ))
        return out

    fs = assign_folds(sp, k, seed)
    fl = assign_folds(ln, k, seed + 1000)
    ps, pl = pair_folds(sp, fs), pair_folds(ln, fl)
    for f in range(k):
        te = np.where((ps == f) & (pl == f))[0]
        tr_all = np.where((ps != f) & (pl != f))[0]
        out.append(dict(
            fold=f,
            test=te,
            train_all=tr_all,
            held=sorted(g for g, v in fs.items() if v == f),
            held_variant=sorted(g for g, v in fl.items() if v == f),
            excluded=int(len(sp) - len(te) - len(tr_all)),
            val_groups=sp,
        ))
    return out


def run_protocol(protocol: str, data, cfg, args, device, logger,
                 y, sp, ln, out_dir: Path) -> Tuple[List[Dict], Dict, List[Dict]]:
    """Train every outer fold of one protocol. Returns (rows, pooled, lc_rows)."""
    n_cls = data["num_classes"]
    names = CLASS_NAMES.get(n_cls, [str(i) for i in range(n_cls)])
    rows: List[Dict] = []
    lc_rows: List[Dict] = []
    pool_yt, pool_yp, pool_ct, pool_cp = [], [], [], []

    for rep in range(args.repeats):
        for s in make_splits(protocol, rep, args, y, sp, ln):
            f, te, tr_all = s["fold"], s["test"], s["train_all"]
            if len(te) < args.min_test or len(tr_all) < args.min_train:
                logger.warning(f"  {protocol} rep{rep} fold{f}: skipped "
                               f"(test={len(te)}, train={len(tr_all)})")
                continue

            seed = args.seed + rep
            if s["val_groups"] is None:
                tr, va = stratified_split(tr_all, y, args.val_frac, seed)
                vmode = "stratified"
            else:
                tr, va, vmode = group_val_split(tr_all, s["val_groups"],
                                                args.val_frac, seed)

            targs = SimpleNamespace(
                reg_loss=args.reg_loss, sigma=args.sigma, variant=args.variant,
                no_sam=False, epochs=args.epochs,
                stage1_epochs=args.stage1_epochs,
                temperature_scaling=True, log_every_epoch=False)

            logger.info(f"  {protocol} rep{rep} fold{f} | train {len(tr)} "
                        f"val {len(va)} test {len(te)} | val={vmode}"
                        + (f" | held: {', '.join(map(str, s['held']))}" if s["held"] else ""))

            res = train_one_run(data, cfg, targs, tr, va, te, device, logger, seed)
            m = res["test_metrics"]

            row = {"protocol": protocol, "repeat": rep, "fold": f,
                   "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                   "excluded": s["excluded"], "val_mode": vmode,
                   "held_groups": "|".join(map(str, s["held"])),
                   "held_variants": "|".join(map(str, s["held_variant"] or []))}
            for k_ in REPORT:
                v = m.get(k_)
                row[k_] = float(v) if v is not None and np.isfinite(v) else None
            rows.append(row)

            prows = prediction_rows(data, res, names, f, seed)
            pdir = out_dir / "predictions" / protocol
            pdir.mkdir(parents=True, exist_ok=True)
            write_csv(pdir / f"rep{rep}_fold{f}.csv", prows)

            o = res["test_outputs"]
            pool_yt.append(np.asarray(o["pkd_true"]))
            pool_yp.append(np.asarray(o["pkd_pred"]))
            pool_ct.append(np.asarray(o["cls_true"]))
            pool_cp.append(np.asarray(o["logits"]).argmax(axis=1))

            if args.learning_curve:
                lc_rows += run_learning_curve(data, cfg, targs, tr, va, te,
                                              device, logger, seed, y,
                                              protocol, rep, f, args)

    pooled = {}
    if pool_yt:
        pooled = pooled_metrics_from_folds(
            np.concatenate(pool_yt), np.concatenate(pool_yp),
            np.concatenate(pool_ct), np.concatenate(pool_cp))
    return rows, pooled, lc_rows


def run_learning_curve(data, cfg, targs, tr, va, te, device, logger, seed, y,
                       protocol, rep, fold, args) -> List[Dict]:
    """Retrain on stratified subsets of this fold's training set."""
    rows = []
    rng = np.random.default_rng(seed)
    for frac in args.lc_fractions:
        if frac >= 1.0:
            sub = tr
        else:
            n = max(args.min_train, int(round(frac * len(tr))))
            if n >= len(tr):
                sub = tr
            else:
                sub = np.concatenate([
                    rng.choice(tr[y[tr] == c],
                               max(1, int(round(frac * int((y[tr] == c).sum())))),
                               replace=False)
                    for c in np.unique(y[tr]) if (y[tr] == c).any()])
        if len(sub) < args.min_train:
            continue
        logger.info(f"    lc {protocol} rep{rep} fold{fold} frac={frac:.2f} "
                    f"n_train={len(sub)}")
        res = train_one_run(data, cfg, targs, sub, va, te, device, logger, seed)
        m = res["test_metrics"]
        row = {"protocol": protocol, "repeat": rep, "fold": fold,
               "fraction": frac, "n_train": len(sub)}
        for k_ in REPORT:
            v = m.get(k_)
            row[k_] = float(v) if v is not None and np.isfinite(v) else None
        rows.append(row)
    return rows


def per_group_table(rows: List[Dict]) -> List[Dict]:
    """One row per held-out group, averaged over the folds that held it out."""
    acc: Dict[tuple, List[Dict]] = {}
    for r in rows:
        if not r["held_groups"]:
            continue
        for g in r["held_groups"].split("|"):
            acc.setdefault((r["protocol"], g), []).append(r)
    out = []
    for (proto, g), sel in sorted(acc.items()):
        row = {"protocol": proto, "held_group": g, "n_folds": len(sel),
               "n_test": int(np.sum([s["n_test"] for s in sel]))}
        for k_ in REPORT:
            v = [s[k_] for s in sel if s.get(k_) is not None]
            row[k_] = round(float(np.mean(v)), 5) if v else None
        out.append(row)
    return out


def gap_table(summary: Dict[str, Dict]) -> List[Dict]:
    """Random CV minus each grouped protocol, flagged against run-to-run SD."""
    ref = summary.get("random")
    if not ref:
        return []
    out = []
    for proto, block in summary.items():
        if proto == "random":
            continue
        for k_ in REPORT:
            if k_ not in block or k_ not in ref:
                continue
            gap = ref[k_]["mean"] - block[k_]["mean"]
            sd = ref[k_].get("std", 0.0) or 0.0
            out.append({"protocol": proto, "metric": k_,
                        "random_mean": round(ref[k_]["mean"], 5),
                        "grouped_mean": round(block[k_]["mean"], 5),
                        "gap": round(float(gap), 5),
                        "random_sd": round(float(sd), 5),
                        "exceeds_random_sd": bool(abs(gap) > sd) if sd else ""})
    return out


LEGACY_NAME = {"random": "random_cv", "species": "loso",
               "variant": "lovo", "double": "double"}


def legacy_summary(rows, summary, pooled_all, gaps) -> Dict:
    """
    Emit `generalization_summary.json` in a flat shape for downstream table
    collection.
    """
    protocols = {}
    for proto, block in summary.items():
        sel = [r for r in rows if r["protocol"] == proto]
        if not sel:
            continue
        protocols[LEGACY_NAME.get(proto, proto)] = {
            "n_runs": len(sel),
            "n_train_median": int(np.median([r["n_train"] for r in sel])),
            "n_test_total": int(np.sum([r["n_test"] for r in sel])),
            "across_run": block,
            "pooled": pooled_all.get(proto, {}),
        }
    gap_rows = [{"protocol": LEGACY_NAME.get(g["protocol"], g["protocol"]),
                 "metric": g["metric"],
                 "gap_random_minus_grouped": g["gap"],
                 "gap_exceeds_random_sd": g["exceeds_random_sd"]}
                for g in gaps]
    return {"protocols": protocols, "generalization_gap": gap_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Grouped nested CV: species, variant, both")
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/nested_cv")
    ap.add_argument("--protocol", default="species",
                    choices=list(PROTOCOLS) + ["all"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--stage1-epochs", type=int, default=None)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--reg-loss", default="tobit")
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-test", type=int, default=10)
    ap.add_argument("--min-train", type=int, default=30)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--lc-fractions", type=float, nargs="+",
                    default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--species-key", default="species")
    ap.add_argument("--variant-key", default="lineage")
    ap.add_argument("--with-random", action="store_true",
                    help="also run the random-CV reference so the gap table is written")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logger = get_logger(out / "nested_cv.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Config.from_yaml(args.config) if args.config else Config()
    data = load_npz(args.data)
    y = data["class_ids"]

    if "metadata" not in data:
        logger.error("the npz has no `metadata` array. Add species and lineage "
                     "to each record, then rebuild with preprocessing.py.")
        return 1
    sp = groups_from_metadata(data["metadata"], args.species_key)
    ln = groups_from_metadata(data["metadata"], args.variant_key)
    summarize_groups(sp, "species")
    summarize_groups(ln, "variant")

    if args.protocol == "all":
        protocols = list(PROTOCOLS)
    else:
        protocols = [args.protocol]
        if args.with_random and args.protocol != "random":
            protocols.append("random")

    if args.dry_run:
        total = 0
        for proto in protocols:
            for rep in range(args.repeats):
                for s in make_splits(proto, rep, args, y, sp, ln):
                    ok = len(s["test"]) >= args.min_test and len(s["train_all"]) >= args.min_train
                    total += 1 if ok else 0
                    logger.info(f"{proto} rep{rep} fold{s['fold']}: "
                                f"train={len(s['train_all'])} test={len(s['test'])}"
                                f"{'' if ok else '  SKIPPED'}"
                                + (f" | held: {', '.join(map(str, s['held']))}"
                                   if s["held"] else ""))
        mult = len(args.lc_fractions) + 1 if args.learning_curve else 1
        logger.info(f"\n{total} outer trainings"
                    + (f" x {mult} with the learning curve = {total * mult}"
                       if args.learning_curve else ""))
        return 0

    all_rows: List[Dict] = []
    all_lc: List[Dict] = []
    pooled_all: Dict[str, Dict] = {}
    summary: Dict[str, Dict] = {}

    t0 = time.time()
    for proto in protocols:
        logger.info(f"\n=== protocol: {proto} ===")
        rows, pooled, lc = run_protocol(proto, data, cfg, args, device, logger,
                                        y, sp, ln, out)
        all_rows += rows
        all_lc += lc
        pooled_all[proto] = pooled
        if rows:
            clean = [{k: (np.nan if v is None else v) for k, v in r.items()}
                     for r in rows]
            summary[proto] = aggregate(clean, list(REPORT))

    write_csv(out / "per_fold.csv", all_rows)
    write_csv(out / "per_group.csv", per_group_table(all_rows))
    (out / "pooled.json").write_text(json.dumps(pooled_all, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gaps = gap_table(summary)
    if gaps:
        write_csv(out / "generalization_gap.csv", gaps)
    if all_lc:
        write_csv(out / "learning_curve.csv", all_lc)
    (out / "generalization_summary.json").write_text(
        json.dumps(legacy_summary(all_rows, summary, pooled_all, gaps), indent=2),
        encoding="utf-8")

    logger.info(f"\n{len(all_rows)} outer folds in {(time.time() - t0) / 60:.1f} min")
    logger.info(f"{'protocol':<12}{'r2_obs':>16}{'f1_macro':>16}")
    for proto in protocols:
        b = summary.get(proto, {})
        def cell(k_):
            if k_ not in b:
                return "-"
            return f"{b[k_]['mean']:.3f} +/- {b[k_].get('std', 0.0):.3f}"
        logger.info(f"{proto:<12}{cell('r2_obs'):>16}{cell('f1_macro'):>16}")
    if gaps:
        logger.info("\ngeneralization_gap.csv is the table to report: random CV "
                    "minus each grouped protocol. A gap inside the run-to-run SD "
                    "of the random protocol is a stronger result than a large "
                    "one, so report it either way.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
