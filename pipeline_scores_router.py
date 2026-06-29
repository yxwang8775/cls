"""
End-to-end pipeline for the *scores-only* router classifier
(calib vs single).

The pipeline is intentionally self-contained so it can be transferred to a new
dataset by changing only the JSON field names (CLI flags) and the data path.

What it does
------------
1. `train`   : build features, run 5-fold CV (LR / HGB / LightGBM / LightGBM-deep),
               search a 4-way blend weight on OOF, then refit each base model on
               the full data and save the bundle (one .joblib file).
2. `predict` : load a bundle and emit predictions (proba / label) for every
               row of a jsonl file.
3. `eval`    : same as `predict` but the input must contain `label` and we
               print metrics.

Bundle file layout (.joblib)
----------------------------
{
  "feat_names":       List[str],
  "scaler":           StandardScaler   (fitted on full data, used by logreg),
  "models":           {name: fitted_estimator},     # 4 estimators
  "blend_weights":    {name: float},                # sums to 1
  "threshold":        float,                        # default 0.5
  "label2id":         {"calib": 0, "single": 1},
  "id2label":         {0: "calib", 1: "single"},
  "config":           {...},                        # data path / fields / EXTENDED
  "metrics":          {"oof": {...}, "blend_oof": {...}},
}

Examples
--------
# Train on the current dataset
python pipeline_scores_router.py train \
    --data router_question_responses_label_rm_scores.jsonl \
    --out_dir router_bundle

# Predict on new data (no labels needed)
python pipeline_scores_router.py predict \
    --bundle router_bundle/router.joblib \
    --data new_data.jsonl \
    --out_jsonl new_data.pred.jsonl

# Evaluate on a labelled jsonl
python pipeline_scores_router.py eval \
    --bundle router_bundle/router.joblib \
    --data router_question_responses_label_rm_scores.jsonl
"""
from __future__ import annotations

import os
import sys
import time

# --- earliest possible logging: BEFORE any heavy imports -----------------
_BOOT_T0 = time.time()
# Force unbuffered stdout/stderr so progress shows up under tee/nohup/pipes.
try:
    sys.stdout.reconfigure(line_buffering=True)  # py>=3.7
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass
os.environ.setdefault("PYTHONUNBUFFERED", "1")


def _boot(msg: str) -> None:
    print(f"[boot {time.time() - _BOOT_T0:5.2f}s] {msg}", flush=True)


_boot(f"python={sys.version.split()[0]}  pid={os.getpid()}  cwd={os.getcwd()}")
_boot(f"argv={sys.argv}")

_boot("importing stdlib (argparse / json / collections / itertools / typing)")
import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from itertools import product  # noqa: E402
from typing import Dict, List, Tuple  # noqa: E402

_boot("importing numpy")
import numpy as np  # noqa: E402
_boot("importing joblib")
import joblib  # noqa: E402
_boot("importing sklearn")
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

_boot("importing lightgbm (this can be the slow one)")
try:
    import lightgbm as lgb  # noqa: E402
    HAS_LGB = True
    _boot(f"lightgbm OK, version={lgb.__version__}")
except ImportError as e:
    HAS_LGB = False
    _boot(f"lightgbm import FAILED: {e}")

_boot("all imports done")


# --- SIGUSR1 -> dump all thread stacks (useful when stuck) --------------
def _dump_stacks(signum, frame):  # pragma: no cover
    sys.stderr.write("\n========= SIGUSR1: dumping stacks =========\n")
    for tid, fr in sys._current_frames().items():
        sys.stderr.write(f"--- thread {tid} ---\n")
        traceback.print_stack(fr, file=sys.stderr)
    sys.stderr.write("========= end of stacks =========\n")
    sys.stderr.flush()


try:
    signal.signal(signal.SIGUSR1, _dump_stacks)
    _boot("SIGUSR1 handler registered (kill -USR1 <pid> to dump stacks)")
except Exception as e:
    _boot(f"SIGUSR1 handler NOT registered: {e}")


# =============================================================================
# Constants
# =============================================================================
DEFAULT_LABEL2ID = {"calib": 0, "single": 1}
RANDOM_STATE = 42
N_SPLITS = 5
EXTENDED = True  # use the P1 extended feature set


# =============================================================================
# Logging helper
# =============================================================================
_T0 = time.time()


def log(msg: str) -> None:
    """Stdout logger that always flushes (so progress shows up in piped logs)."""
    elapsed = time.time() - _T0
    line = f"[{elapsed:7.1f}s] {msg}"
    print(line, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()


# =============================================================================
# Feature engineering  (kept BYTE-FOR-BYTE compatible with train_scores_only.py)
# =============================================================================
def _skew(x: np.ndarray) -> float:
    m = x.mean()
    s = x.std() + 1e-8
    return float(((x - m) ** 3).mean() / (s ** 3))


def _kurt(x: np.ndarray) -> float:
    m = x.mean()
    s = x.std() + 1e-8
    return float(((x - m) ** 4).mean() / (s ** 4) - 3.0)


def vec_stats(x: np.ndarray, prefix: str) -> dict:
    x = np.asarray(x, dtype=np.float64)
    sx = np.sort(x)
    return {
        f"{prefix}_mean": x.mean(),
        f"{prefix}_std": x.std(),
        f"{prefix}_min": x.min(),
        f"{prefix}_max": x.max(),
        f"{prefix}_range": x.max() - x.min(),
        f"{prefix}_median": np.median(x),
        f"{prefix}_q25": np.quantile(x, 0.25),
        f"{prefix}_q75": np.quantile(x, 0.75),
        f"{prefix}_iqr": np.quantile(x, 0.75) - np.quantile(x, 0.25),
        f"{prefix}_top1_minus_top2": sx[-1] - sx[-2],
        f"{prefix}_top1_minus_bot1": sx[-1] - sx[0],
        f"{prefix}_top2_mean": sx[-2:].mean(),
        f"{prefix}_bot2_mean": sx[:2].mean(),
        f"{prefix}_skew": _skew(x),
        f"{prefix}_kurt": _kurt(x),
        f"{prefix}_cv": x.std() / (x.mean() + 1e-8),
        f"{prefix}_n_perfect": float((x >= 0.999).sum()),
        f"{prefix}_n_low": float((x < 0.5).sum()),
    }


def cross_stats(s: np.ndarray, c: np.ndarray) -> dict:
    s = np.asarray(s, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    diff = s - c
    if s.std() < 1e-8 or c.std() < 1e-8:
        corr = 0.0
    else:
        corr = float(np.corrcoef(s, c)[0, 1])
    rs = np.argsort(np.argsort(s)).astype(float)
    rc = np.argsort(np.argsort(c)).astype(float)
    if rs.std() < 1e-8 or rc.std() < 1e-8:
        spearman = 0.0
    else:
        spearman = float(np.corrcoef(rs, rc)[0, 1])
    same_top = float(np.argmax(s) == np.argmax(c))
    same_bot = float(np.argmin(s) == np.argmin(c))
    return {
        "diff_mean": diff.mean(),
        "diff_std": diff.std(),
        "diff_abs_mean": np.abs(diff).mean(),
        "diff_max": diff.max(),
        "diff_min": diff.min(),
        "corr_pearson": corr,
        "corr_spearman": spearman,
        "same_argmax": same_top,
        "same_argmin": same_bot,
        "single_better_count": float((diff > 0).sum()),
        "calib_better_count": float((diff < 0).sum()),
        "tie_count": float((diff == 0).sum()),
        "range_gap_calib_minus_single": (c.max() - c.min()) - (s.max() - s.min()),
        "std_gap_calib_minus_single": c.std() - s.std(),
    }


def shape_stats(x: np.ndarray, prefix: str) -> dict:
    x = np.asarray(x, dtype=np.float64)
    sx = np.sort(x)
    diffs = np.diff(sx)
    rounded = np.round(x * 20.0) / 20.0
    n_distinct = float(len(set(rounded.tolist())))
    p = x.clip(1e-6) / (x.clip(1e-6).sum() + 1e-8)
    hhi = float((p ** 2).sum())
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    out = {
        f"{prefix}_top1_minus_top3": float(sx[-1] - sx[-3]) if len(sx) >= 3 else 0.0,
        f"{prefix}_top2_minus_bot2": float(sx[-2:].mean() - sx[:2].mean()),
        f"{prefix}_top1_over_mean": float(sx[-1] / (x.mean() + 1e-8)),
        f"{prefix}_winner_margin_ratio": float((sx[-1] - sx[-2]) / (sx[-1] - sx[0] + 1e-8)),
        f"{prefix}_n_distinct": n_distinct,
        f"{prefix}_hhi": hhi,
        f"{prefix}_entropy": entropy,
        f"{prefix}_mean_gap": float(diffs.mean()) if len(diffs) else 0.0,
        f"{prefix}_max_gap": float(diffs.max()) if len(diffs) else 0.0,
    }
    # 7 adjacent gaps in sorted order (assumes 8-vector)
    for i in range(7):
        out[f"{prefix}_sorted_diff_{i}"] = float(diffs[i]) if i < len(diffs) else 0.0
    return out


def cross_stats_ext(s: np.ndarray, c: np.ndarray) -> dict:
    s = np.asarray(s, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    rs = np.argsort(np.argsort(s))
    rc = np.argsort(np.argsort(c))
    rdiff = (rs - rc).astype(np.float64)
    top2_s = set(np.argsort(s)[-2:].tolist())
    top2_c = set(np.argsort(c)[-2:].tolist())
    top3_s = set(np.argsort(s)[-3:].tolist())
    top3_c = set(np.argsort(c)[-3:].tolist())
    bot2_s = set(np.argsort(s)[:2].tolist())
    bot2_c = set(np.argsort(c)[:2].tolist())
    return {
        "rank_diff_abs_sum": float(np.abs(rdiff).sum()),
        "rank_diff_max": float(np.abs(rdiff).max()),
        "rank_diff_std": float(rdiff.std()),
        "top2_overlap": float(len(top2_s & top2_c)),
        "top3_overlap": float(len(top3_s & top3_c)),
        "bot2_overlap": float(len(bot2_s & bot2_c)),
        "winner_margin_s": float(np.sort(s)[-1] - np.sort(s)[-2]),
        "winner_margin_c": float(np.sort(c)[-1] - np.sort(c)[-2]),
        "winner_margin_diff": float((np.sort(s)[-1] - np.sort(s)[-2]) -
                                    (np.sort(c)[-1] - np.sort(c)[-2])),
        "std_x": float(s.std() * c.std()),
        "range_x": float((s.max() - s.min()) * (c.max() - c.min())),
        "n_perfect_x": float((s >= 0.999).sum() * (c >= 0.999).sum()),
        "std_ratio_c_over_s": float(c.std() / (s.std() + 1e-6)),
        "range_ratio_c_over_s": float((c.max() - c.min()) / (s.max() - s.min() + 1e-6)),
        "mean_ratio_c_over_s": float(c.mean() / (s.mean() + 1e-8)),
    }


def featurize_one(s: List[float], c: List[float]) -> Dict[str, float]:
    """Compute the dict of features for a single sample."""
    s_arr = np.asarray(s, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    feat: Dict[str, float] = {}
    feat.update(vec_stats(s_arr, "s"))
    feat.update(vec_stats(c_arr, "c"))
    feat.update(cross_stats(s_arr, c_arr))
    if EXTENDED:
        feat.update(shape_stats(s_arr, "s"))
        feat.update(shape_stats(c_arr, "c"))
        feat.update(cross_stats_ext(s_arr, c_arr))
    s_sorted = np.sort(s_arr)
    c_sorted = np.sort(c_arr)
    n = len(s_sorted)
    for i in range(n):
        feat[f"s_sorted_{i}"] = float(s_sorted[i])
        feat[f"c_sorted_{i}"] = float(c_sorted[i])
    return feat


def build_matrix(rows: List[dict],
                 single_field: str,
                 calib_field: str,
                 label_field: str,
                 label2id: Dict[str, int],
                 require_label: bool = True,
                 log_every: int = 2000,
                 ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build (X, y, feat_names). y is None-shaped if require_label=False."""
    log(f"build_matrix: featurizing {len(rows)} rows  "
        f"(single={single_field!r}, calib={calib_field!r}, "
        f"label={label_field!r}, require_label={require_label})")
    t0 = time.time()
    feat_names: List[str] = []
    X_dicts: List[Dict[str, float]] = []
    y_list: List[int] = []
    for i, d in enumerate(rows):
        if single_field not in d or calib_field not in d:
            raise KeyError(f"Row missing required field {single_field!r} or "
                           f"{calib_field!r}. Available: {list(d.keys())[:10]}")
        feat = featurize_one(d[single_field], d[calib_field])
        if not feat_names:
            feat_names = list(feat.keys())
            log(f"build_matrix: feature dim = {len(feat_names)}")
        X_dicts.append(feat)
        if require_label:
            if label_field not in d:
                raise KeyError(f"Row missing label field {label_field!r}.")
            lab = d[label_field]
            if lab not in label2id:
                raise ValueError(f"Unknown label {lab!r}. Known: {list(label2id)}")
            y_list.append(label2id[lab])
        if (i + 1) % log_every == 0:
            log(f"build_matrix: {i + 1}/{len(rows)} featurized  "
                f"({time.time() - t0:.1f}s)")
    log(f"build_matrix: stacking {len(X_dicts)}x{len(feat_names)} matrix")
    X = np.array([[fd[k] for k in feat_names] for fd in X_dicts],
                 dtype=np.float64)
    y = np.array(y_list, dtype=np.int64) if require_label else np.zeros(0, dtype=np.int64)
    log(f"build_matrix: done in {time.time() - t0:.1f}s  "
        f"X.shape={X.shape}  y.shape={y.shape}")
    return X, y, feat_names


def load_jsonl(path: str, log_every: int = 5000) -> List[dict]:
    file_size = os.path.getsize(path)
    log(f"load_jsonl: opening {path}  ({file_size/1e6:.1f} MB)")
    rows: List[dict] = []
    t0 = time.time()
    with open(path, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if (i + 1) % log_every == 0:
                log(f"load_jsonl: {i + 1} lines parsed  ({time.time() - t0:.1f}s)")
    log(f"load_jsonl: done, {len(rows)} rows in {time.time() - t0:.1f}s")
    return rows


# =============================================================================
# Metrics
# =============================================================================
def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_pc, r_pc, f_pc, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(acc),
        "f1_macro": float(f_macro),
        "f1_weighted": float(f_w),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_calib": float(f_pc[0]),
        "f1_single": float(f_pc[1]),
        "precision_calib": float(p_pc[0]),
        "recall_calib": float(r_pc[0]),
        "precision_single": float(p_pc[1]),
        "recall_single": float(r_pc[1]),
    }


def fmt_metrics(m: dict) -> str:
    """Single-line summary with per-class P/R/F1 for both labels."""
    return (
        f"acc={m['accuracy']:.4f}  "
        f"f1_macro={m['f1_macro']:.4f}  f1_w={m['f1_weighted']:.4f}  "
        f"P_macro={m['precision_macro']:.4f}  R_macro={m['recall_macro']:.4f}  "
        f"| calib  P={m['precision_calib']:.4f} R={m['recall_calib']:.4f} F1={m['f1_calib']:.4f}  "
        f"| single P={m['precision_single']:.4f} R={m['recall_single']:.4f} F1={m['f1_single']:.4f}"
    )


def fmt_metrics_block(m: dict, indent: str = "    ") -> str:
    """Multi-line, easier to scan in a terminal / log file."""
    lines = [
        f"{indent}accuracy        : {m['accuracy']:.4f}",
        f"{indent}f1_macro        : {m['f1_macro']:.4f}",
        f"{indent}f1_weighted     : {m['f1_weighted']:.4f}",
        f"{indent}precision_macro : {m['precision_macro']:.4f}",
        f"{indent}recall_macro    : {m['recall_macro']:.4f}",
        f"{indent}--- per-class ---",
        f"{indent}calib   : P={m['precision_calib']:.4f}  "
        f"R={m['recall_calib']:.4f}  F1={m['f1_calib']:.4f}",
        f"{indent}single  : P={m['precision_single']:.4f}  "
        f"R={m['recall_single']:.4f}  F1={m['f1_single']:.4f}",
    ]
    return "\n".join(lines)


# =============================================================================
# Model factories
# =============================================================================
def make_lr():
    return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)


def make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )


def make_lgb():
    return lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=31,
        min_child_samples=20, reg_alpha=0.0, reg_lambda=1.0,
        subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
        class_weight="balanced", random_state=RANDOM_STATE,
        n_jobs=-1, verbose=-1,
    )


def make_lgb_deep():
    return lgb.LGBMClassifier(
        n_estimators=4000, learning_rate=0.015, num_leaves=63,
        min_child_samples=40, reg_alpha=0.1, reg_lambda=2.0,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=RANDOM_STATE,
        n_jobs=-1, verbose=-1,
    )


# =============================================================================
# Training: 5-fold OOF -> blend search -> full-data refit
# =============================================================================
def _model_specs():
    """Return list of (name, factory, needs_scaling, fit_kwargs_fn)."""
    specs = [
        ("logreg",        make_lr,       True,  None),
        ("hgb",           make_hgb,      False, None),
    ]
    if HAS_LGB:
        specs += [
            ("lightgbm",      make_lgb,      False,
             lambda Xv, yv: dict(eval_set=[(Xv, yv)],
                                 callbacks=[lgb.early_stopping(50, verbose=False)])),
            ("lightgbm_deep", make_lgb_deep, False,
             lambda Xv, yv: dict(eval_set=[(Xv, yv)],
                                 callbacks=[lgb.early_stopping(80, verbose=False)])),
        ]
    return specs


def run_cv(X: np.ndarray, y: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """Return per-model (oof_proba, metrics)."""
    specs = _model_specs()
    log(f"run_cv: models = {[n for n, *_ in specs]}")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_probas: Dict[str, np.ndarray] = {n: np.zeros(len(y)) for n, *_ in specs}

    fold_iter = list(skf.split(X, y))
    for fold, (tr, va) in enumerate(fold_iter):
        log(f"run_cv: ===== fold {fold + 1}/{len(fold_iter)} "
            f"(train={len(tr)}  val={len(va)}) =====")
        X_tr, X_va = X[tr], X[va]
        y_tr, y_va = y[tr], y[va]
        for name, factory, needs_scale, fit_kw_fn in specs:
            t0 = time.time()
            log(f"run_cv:   [fold {fold}] fitting {name} ...")
            if needs_scale:
                sc = StandardScaler()
                X_tr_use = sc.fit_transform(X_tr)
                X_va_use = sc.transform(X_va)
            else:
                X_tr_use, X_va_use = X_tr, X_va
            model = factory()
            if fit_kw_fn is not None:
                model.fit(X_tr_use, y_tr, **fit_kw_fn(X_va_use, y_va))
            else:
                model.fit(X_tr_use, y_tr)
            va_proba = model.predict_proba(X_va_use)[:, 1]
            oof_probas[name][va] = va_proba
            # Per-fold per-model metrics: helps spot a single bad fold.
            va_pred = (va_proba >= 0.5).astype(int)
            fold_m = compute_metrics(y_va, va_pred)
            log(f"run_cv:   [fold {fold}] {name:<14s} done in "
                f"{time.time() - t0:.1f}s  {fmt_metrics(fold_m)}")
        log(f"run_cv: fold {fold} complete")

    log("run_cv: ===== OOF summary (threshold=0.5) =====")
    metrics: Dict[str, dict] = {}
    for name, proba in oof_probas.items():
        pred = (proba >= 0.5).astype(int)
        m = compute_metrics(y, pred)
        metrics[name] = m
        log(f"OOF/{name:<14s}  {fmt_metrics(m)}")
        log(f"OOF/{name:<14s}  per-class detail:\n"
            f"{fmt_metrics_block(m, indent='      ')}")
        cm = confusion_matrix(y, pred, labels=[0, 1])
        log(f"OOF/{name:<14s}  confusion (rows=true, cols=pred; 0=calib, 1=single):\n"
            f"      {cm[0].tolist()}\n      {cm[1].tolist()}")
    return oof_probas, metrics


def search_blend_weights(oof_probas: Dict[str, np.ndarray],
                         y: np.ndarray,
                         step: float = 0.05
                         ) -> Tuple[Dict[str, float], dict]:
    """Exhaustive simplex search picking the f1_macro maximiser at threshold=0.5."""
    names = list(oof_probas.keys())
    P = np.stack([oof_probas[n] for n in names], axis=1)  # (N, M)
    M = P.shape[1]
    grid = [round(x, 3) for x in np.arange(0, 1.0 + 1e-9, step)]
    n_total = len(grid) ** M
    log(f"search_blend_weights: {M} models={names}, grid_pts={len(grid)}, "
        f"raw combos={n_total}, will keep only the simplex (sum=1)")
    t0 = time.time()
    last_log = t0
    best_w, best_f, best_pred, _best_proba = None, -1.0, None, None
    n_seen = 0
    n_valid = 0
    for w in product(grid, repeat=M):
        n_seen += 1
        if abs(sum(w) - 1.0) > 1e-6:
            continue
        n_valid += 1
        proba = (P * np.array(w)).sum(axis=1)
        pred = (proba >= 0.5).astype(int)
        f = f1_score(y, pred, average="macro", zero_division=0)
        if f > best_f:
            best_f, best_w, best_pred, _best_proba = f, w, pred, proba
            best_m = compute_metrics(y, pred)
            log(f"search_blend_weights: new best  w={w}  {fmt_metrics(best_m)}")
        # progress: every 5000 combos OR every 5s, whichever first
        now = time.time()
        if n_seen % 5000 == 0 or (now - last_log) > 5.0:
            log(f"search_blend_weights: scanned {n_seen}/{n_total}  "
                f"valid={n_valid}  best_f1={best_f:.4f}  "
                f"elapsed={now - t0:.1f}s")
            last_log = now
    weights = {n: float(w) for n, w in zip(names, best_w)}
    m = compute_metrics(y, best_pred)
    log(f"search_blend_weights: done in {time.time() - t0:.1f}s  "
        f"({n_valid} simplex points evaluated)")
    log(f"blend weights = {weights}")
    log(f"blend metrics (one-line): {fmt_metrics(m)}")
    log("blend metrics (detail):\n" + fmt_metrics_block(m, indent="    "))
    cm = confusion_matrix(y, best_pred, labels=[0, 1])
    log("blend confusion (rows=true, cols=pred; 0=calib, 1=single):\n"
        f"    {cm[0].tolist()}\n    {cm[1].tolist()}")
    return weights, m


def fit_full(X: np.ndarray, y: np.ndarray
             ) -> Tuple[StandardScaler, Dict[str, object]]:
    """Refit each base model on the full data."""
    log(f"fit_full: refitting on full data X={X.shape}")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models: Dict[str, object] = {}
    for name, factory, needs_scale, _fit_kw in _model_specs():
        t0 = time.time()
        log(f"fit_full: training {name} ...")
        m = factory()
        # No early stopping when refitting on the full data — use a fixed
        # n_estimators baked into the factory. (This is the standard practice
        # for CV-tuned boosters.)
        m.fit(X_scaled if needs_scale else X, y)
        models[name] = m
        log(f"fit_full: {name} done in {time.time() - t0:.1f}s")
    return scaler, models


def predict_with_bundle(bundle: dict, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (proba, label_id)."""
    scaler: StandardScaler = bundle["scaler"]
    weights: Dict[str, float] = bundle["blend_weights"]
    threshold: float = bundle.get("threshold", 0.5)
    X_scaled = scaler.transform(X)
    proba = np.zeros(len(X), dtype=np.float64)
    for name, w in weights.items():
        if w == 0.0:
            continue
        model = bundle["models"][name]
        # Determine if this model was fit on scaled or raw features.
        # Convention: only `logreg` uses scaling.
        X_use = X_scaled if name == "logreg" else X
        proba += w * model.predict_proba(X_use)[:, 1]
    pred = (proba >= threshold).astype(int)
    return proba, pred


# =============================================================================
# Sub-commands
# =============================================================================
def cmd_train(args: argparse.Namespace) -> None:
    log(f"cmd_train: ENTER  args={vars(args)}")
    log(f"cmd_train: out_dir={args.out_dir}  has_lightgbm={HAS_LGB}")
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_jsonl(args.data)
    log(f"cmd_train: label dist = "
        f"{Counter(r[args.label_field] for r in rows)}")

    label2id = DEFAULT_LABEL2ID
    X, y, feat_names = build_matrix(
        rows, args.single_field, args.calib_field, args.label_field,
        label2id, require_label=True,
    )
    log(f"cmd_train: X={X.shape}  y={y.shape}  #feat={len(feat_names)}")

    # 1. CV to get OOF probabilities
    log(f"cmd_train: --- step 1: {N_SPLITS}-fold CV ---")
    oof_probas, oof_metrics = run_cv(X, y)

    # 2. Search blend weights on OOF
    log(f"cmd_train: --- step 2: blend weight search (step={args.blend_step}) ---")
    weights, blend_metrics = search_blend_weights(oof_probas, y, step=args.blend_step)

    # 3. Refit on full data
    log(f"cmd_train: --- step 3: refit on full data ---")
    scaler, models = fit_full(X, y)

    # 4. Save bundle
    bundle = {
        "feat_names": feat_names,
        "scaler": scaler,
        "models": models,
        "blend_weights": weights,
        "threshold": 0.5,
        "label2id": label2id,
        "id2label": {v: k for k, v in label2id.items()},
        "config": {
            "data_path": os.path.abspath(args.data),
            "single_field": args.single_field,
            "calib_field": args.calib_field,
            "label_field": args.label_field,
            "extended_features": EXTENDED,
            "n_splits": N_SPLITS,
            "random_state": RANDOM_STATE,
            "blend_step": args.blend_step,
            "has_lightgbm": HAS_LGB,
        },
        "metrics": {
            "oof_per_model": oof_metrics,
            "oof_blend": blend_metrics,
        },
    }
    bundle_path = os.path.join(args.out_dir, "router.joblib")
    log(f"cmd_train: --- step 4: saving bundle to {bundle_path} ---")
    joblib.dump(bundle, bundle_path)
    log(f"cmd_train: bundle saved -> {bundle_path}")

    # Also dump a small JSON summary that is human-readable
    summary = {
        "blend_weights": weights,
        "threshold": 0.5,
        "oof_blend_metrics": blend_metrics,
        "oof_per_model_metrics": oof_metrics,
        "n_train_samples": int(len(y)),
        "n_features": len(feat_names),
        "config": bundle["config"],
    }
    summary_path = os.path.join(args.out_dir, "router.summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"cmd_train: summary -> {summary_path}")
    log("cmd_train: ALL DONE")


def cmd_predict(args: argparse.Namespace) -> None:
    log(f"cmd_predict: ENTER  args={vars(args)}")
    log(f"cmd_predict: loading bundle {args.bundle}")
    bundle = joblib.load(args.bundle)
    log("cmd_predict: bundle loaded")
    cfg = bundle["config"]
    single_field = args.single_field or cfg["single_field"]
    calib_field = args.calib_field or cfg["calib_field"]
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]
    id2label = bundle["id2label"]

    rows = load_jsonl(args.data)
    print(f"[predict] {len(rows)} rows")

    X, _, feat_names = build_matrix(
        rows, single_field, calib_field,
        label_field=cfg["label_field"], label2id=bundle["label2id"],
        require_label=False,
    )
    if feat_names != bundle["feat_names"]:
        # Almost always a non-issue (same feature engineering code), but let's
        # be loud if the order changes — that would silently break models.
        raise RuntimeError("Feature name mismatch between bundle and current "
                           "featurizer. Bundle was likely produced by a "
                           "different code revision.")

    # Allow caller to override threshold
    bundle_for_use = {**bundle, "threshold": threshold}
    proba, pred = predict_with_bundle(bundle_for_use, X)

    out_path = args.out_jsonl
    with open(out_path, "w") as f:
        for d, p, yh in zip(rows, proba, pred):
            d_out = dict(d) if args.keep_input else {}
            d_out["pred_proba_single"] = float(p)
            d_out["pred_label"] = id2label[int(yh)]
            f.write(json.dumps(d_out, ensure_ascii=False) + "\n")
    print(f"[predict] wrote {out_path}  (threshold={threshold})")


def cmd_eval(args: argparse.Namespace) -> None:
    log(f"cmd_eval: ENTER  args={vars(args)}")
    log(f"cmd_eval: loading bundle {args.bundle}")
    bundle = joblib.load(args.bundle)
    log("cmd_eval: bundle loaded")
    cfg = bundle["config"]
    single_field = args.single_field or cfg["single_field"]
    calib_field = args.calib_field or cfg["calib_field"]
    label_field = args.label_field or cfg["label_field"]
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]

    rows = load_jsonl(args.data)
    X, y, feat_names = build_matrix(
        rows, single_field, calib_field, label_field,
        bundle["label2id"], require_label=True,
    )
    if feat_names != bundle["feat_names"]:
        raise RuntimeError("Feature name mismatch — see predict for details.")

    bundle_for_use = {**bundle, "threshold": threshold}
    proba, pred = predict_with_bundle(bundle_for_use, X)
    m = compute_metrics(y, pred)
    log(f"cmd_eval: threshold={threshold}")
    log(f"cmd_eval: {fmt_metrics(m)}")
    log("cmd_eval: per-class detail:\n" + fmt_metrics_block(m, indent="    "))
    log("cmd_eval: confusion matrix (rows=true, cols=pred; 0=calib, 1=single)")
    print(confusion_matrix(y, pred), flush=True)
    print(classification_report(y, pred, target_names=["calib", "single"], digits=4),
          flush=True)


# =============================================================================
# CLI
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- train ----
    pt = sub.add_parser("train", help="Train the full pipeline and save a bundle.")
    pt.add_argument("--data", required=True, help="Path to training jsonl.")
    pt.add_argument("--out_dir", required=True, help="Directory to write the bundle into.")
    pt.add_argument("--single_field", default="single_scores")
    pt.add_argument("--calib_field", default="calib_scores")
    pt.add_argument("--label_field", default="label")
    pt.add_argument("--blend_step", type=float, default=0.05,
                    help="Granularity of the simplex search for blend weights.")
    pt.set_defaults(func=cmd_train)

    # ---- predict ----
    pp = sub.add_parser("predict", help="Run inference on a jsonl file.")
    pp.add_argument("--bundle", required=True)
    pp.add_argument("--data", required=True)
    pp.add_argument("--out_jsonl", required=True)
    pp.add_argument("--single_field", default=None,
                    help="Override the field name baked into the bundle.")
    pp.add_argument("--calib_field", default=None)
    pp.add_argument("--threshold", type=float, default=None,
                    help="Override the bundle's default threshold.")
    pp.add_argument("--keep_input", action="store_true",
                    help="If set, keep all original fields in the output.")
    pp.set_defaults(func=cmd_predict)

    # ---- eval ----
    pe = sub.add_parser("eval", help="Evaluate the bundle on a labelled jsonl.")
    pe.add_argument("--bundle", required=True)
    pe.add_argument("--data", required=True)
    pe.add_argument("--single_field", default=None)
    pe.add_argument("--calib_field", default=None)
    pe.add_argument("--label_field", default=None)
    pe.add_argument("--threshold", type=float, default=None)
    pe.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    log("main: parsing args")
    parser = build_parser()
    args = parser.parse_args()
    log(f"main: dispatching to subcommand={args.cmd}")
    args.func(args)
    log("main: returned cleanly")


if __name__ == "__main__":
    log("__main__: start")
    try:
        main()
    except Exception:
        log("__main__: UNCAUGHT EXCEPTION")
        traceback.print_exc()
        raise
    log("__main__: end")

# python -u pipeline_scores_router.py train \
#     --data router_question_responses_label_rm_scores.jsonl \
#     --out_dir router_bundle 2>&1 | tee router_bundle.log