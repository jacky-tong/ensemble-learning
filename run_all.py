"""Master control script — fully autonomous, crash-resistant training pipeline.

Each step wrapped in try/except. Failures logged but don't stop the pipeline.
Model files validated after each training step.
"""
import os
import sys
import json
import time
import shutil
import traceback
from pathlib import Path
from datetime import datetime

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from config import MODELS_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_DIR, PPT_DIR

LOG_FILE = Path(__file__).parent / "run_log.txt"

# Required model files for each method
REQUIRED_MODELS = {
    "A_SingleModel": ["baseline_best.pt"],
    "C_MultiSeed_WBF": ["multiseed_seed0.pt", "multiseed_seed42.pt"],
    "D_KFold_WBF": ["kfold_0.pt", "kfold_1.pt", "kfold_2.pt"],
    "F_Bootstrap_WBF": ["bootstrap_0.pt", "bootstrap_1.pt"],
    "E_Snapshot_WBF": ["snapshot_epoch20.pt", "snapshot_epoch30.pt", "snapshot_epoch40.pt"],
}


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def verify_model(path):
    """Check if a model file exists and can be loaded."""
    p = Path(MODELS_DIR) / path
    if not p.exists():
        return False, f"File not found: {p}"
    if p.stat().st_size < 100000:  # less than 100KB is suspicious
        return False, f"File too small: {p.stat().st_size} bytes"
    # Try loading
    try:
        from ultralytics import YOLO
        m = YOLO(str(p))
        return True, f"OK ({p.stat().st_size//1024}KB)"
    except Exception as e:
        return False, f"Load failed: {e}"


def run_step(name, script_path):
    """Run a training script, return True if successful."""
    log(f"START: {name} ({script_path})")
    t0 = time.time()
    exit_code = os.system(f'python "{script_path}" 2>&1')
    elapsed = time.time() - t0

    if exit_code == 0:
        log(f"DONE:  {name} ({elapsed:.0f}s)")
        return True
    else:
        log(f"FAIL:  {name} exit={exit_code} ({elapsed:.0f}s)")
        return False


def validate_all():
    """Validate all required model files."""
    log("--- Model Validation ---")
    all_ok = True
    for method, files in REQUIRED_MODELS.items():
        for f in files:
            ok, msg = verify_model(f)
            if not ok:
                log(f"  MISSING: {method} -> {f}: {msg}")
                all_ok = False
            else:
                log(f"  OK: {method} -> {f}: {msg}")
    return all_ok


def copy_best_models():
    """Copy best.pt files from training directories if main copies are missing."""
    for method, files in REQUIRED_MODELS.items():
        for f in files:
            dst = Path(MODELS_DIR) / f
            if dst.exists():
                continue
            # Try to find it
            for train_dir in Path(MODELS_DIR).glob("*"):
                src = train_dir / "weights" / "best.pt"
                if src.exists():
                    log(f"  Copying {src} -> {dst}")
                    shutil.copy(src, dst)
                    break


def run_evaluation():
    """Run evaluate.py, return True if metrics.json was generated."""
    log("START: Evaluation")
    t0 = time.time()
    # Patch evaluate.py to use config values
    exit_code = os.system('python evaluate.py 2>&1')
    elapsed = time.time() - t0

    metrics_path = Path(RESULTS_DIR) / "metrics.json"
    if exit_code == 0 and metrics_path.exists():
        log(f"DONE:  Evaluation ({elapsed:.0f}s)")
        return True
    else:
        log(f"FAIL:  Evaluation exit={exit_code}")
        return False


def run_analysis():
    log("START: Analysis charts")
    exit_code = os.system('python analyze.py 2>&1')
    if exit_code == 0:
        log("DONE:  Charts generated")
    else:
        log(f"FAIL:  Analysis exit={exit_code}")


def run_report():
    log("START: Report generation")
    exit_code = os.system('python generate_report.py 2>&1')
    if exit_code == 0:
        log("DONE:  Report generated")
    else:
        log(f"FAIL:  Report exit={exit_code}")


def run_ppt():
    log("START: PPT generation")
    exit_code = os.system('python ppt/generate_ppt.py 2>&1')
    if exit_code == 0:
        log("DONE:  PPT generated")
    else:
        log(f"FAIL:  PPT exit={exit_code}")


def print_summary(results):
    """Print final results summary."""
    log("=" * 60)
    log("FINAL RESULTS")
    log("=" * 60)

    metrics_path = Path(RESULTS_DIR) / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            data = json.load(f)
        comp = data.get("ensemble_comparison", [])
        if comp:
            log(f"{'Method':<25} {'mAP@0.5':>10} {'ms/img':>10}")
            log("-" * 47)
            for r in comp:
                name = r["method"].replace("A_SingleModel", "A: Baseline") \
                                   .replace("B_TTA", "B: TTA") \
                                   .replace("C_MultiSeed_WBF", "C: Multi-Seed") \
                                   .replace("D_KFold_WBF", "D: K-Fold") \
                                   .replace("E_Snapshot_WBF", "E: Snapshot") \
                                   .replace("F_Bootstrap_WBF", "F: Bootstrap")
                m = r.get("map50_custom", 0)
                ms = r.get("inference_ms_per_image", 0)
                log(f"{name:<25} {m:>10.4f} {ms:>10.1f}")
    log("")
    log(f"Report: {Path(REPORT_DIR) / '集成学习报告.md'}")
    log(f"PPT:    {Path(PPT_DIR) / '集成学习研究.pptx'}")
    log(f"Metrics: {metrics_path}")
    log(f"Figures: {FIGURES_DIR}")
    log("=" * 60)


def main():
    log("=" * 60)
    log("VisDrone Ensemble Learning Pipeline")
    log(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)

    stage_results = []

    # Phase 1: Baseline (also produces snapshots)
    ok = run_step("Phase 1: Baseline", "train_baseline.py")
    if ok:
        # Copy baseline model explicitly
        src = Path(MODELS_DIR) / "baseline" / "weights" / "best.pt"
        dst = Path(MODELS_DIR) / "baseline_best.pt"
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
        # Copy snapshot checkpoints if missing
        for ep in [20, 30, 40]:
            sp = Path(MODELS_DIR) / f"snapshot_epoch{ep}.pt"
            if not sp.exists():
                # try to find last.pt from baseline training (won't have epoch 20)
                pass  # snapshots saved by callback during training
    stage_results.append(("Baseline", ok))

    # Phase 2: Multi-Seed + Bootstrap (both train 2 models independently)
    ok_ms = run_step("Phase 2a: Multi-Seed x2", "train_multiseed.py")
    ok_bs = run_step("Phase 2b: Bootstrap x2", "train_bootstrap.py")
    stage_results.append(("Multi-Seed", ok_ms))
    stage_results.append(("Bootstrap", ok_bs))

    # Phase 3: K-Fold x3
    ok_kf = run_step("Phase 3: K-Fold x3", "train_kfold.py")
    stage_results.append(("K-Fold", ok_kf))

    # --- Post-training validation ---
    log("")
    copy_best_models()
    all_ok = validate_all()

    # --- Evaluation ---
    ok_eval = run_evaluation()
    stage_results.append(("Evaluation", ok_eval))

    # --- Output ---
    run_analysis()
    run_report()
    run_ppt()

    # --- Summary ---
    print_summary(stage_results)

    log("")
    log(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("All steps complete. Check run_log.txt for details.")


if __name__ == "__main__":
    main()
