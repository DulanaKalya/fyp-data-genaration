"""Peak-form study (forecast the busiest second in the next h s, all six series): pre-training and lab fine-tuning.

Rule: fyp-5g-network-slicing/rApp/horizon_pretraining/configs/target_peak_rule.json (docs/TARGET_PEAK_STUDY_RULE.md).

    python experiments/peak_study.py --stage all --rapp <path>/rApp/horizon_pretraining --device mps --smoke
    python experiments/peak_study.py --stage all --rapp <path>/rApp/horizon_pretraining --device mps

6 pre-trainings (raw_v2, --target max, MAE loss, lookback 60), 6 lab fine-tunes, then the stage V report.
The real run refuses to start unless the rule is committed unchanged. Outputs under runs/PK/. Resumable: finished
trainings (metrics.json) are skipped. --smoke runs everything with 1-epoch models in a temporary copy and deletes it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmtc_option_a import Driver, environment, git_state, log  # noqa: E402

PEER = Path(__file__).resolve().parents[1]
RULE_REL = "configs/target_peak_rule.json"
RULE_SHA256 = "7386777536ffb7c024f94224cdfdf7e9de08b7348089ad6e2ffc76f2933a5f59"
SERIES = {  # series: (slice, direction, features, deployed run)
    "embb_dl": ("embb", "dl", "uni", "E16/predp_embb_dl_q55_s0"),
    "embb_ul": ("embb", "ul", "uni", "E16/predp_embb_ul_q60_s0"),
    "urllc_dl": ("urllc", "dl", "pair", "LAB/2026-12-04/ft_E14__predp_dl_pair_s0"),
    "urllc_ul": ("urllc", "ul", "uni", "E13/predp_ul_point_s0"),
    "mmtc_dl": ("mmtc", "dl", "uni", "E12/predp_final_point_s0"),
    "mmtc_ul": ("mmtc", "ul", "uni", "E13/predp_ul_point_s0"),
}
PRETRAIN = ["--data", "data/raw_v2", "--model", "predp", "--horizon-mode", "all", "--hidden", "64", "--dropout", "0",
            "--lr", "0.001", "--batch-size", "32", "--max-epochs", "200", "--patience", "20", "--median-filter", "0",
            "--target-mode", "level", "--target", "max", "--loss", "quantile", "--quantile", "0.5",
            "--lookback", "60", "--seed", "0"]
FINETUNE = ["--lr", "0.0001", "--patience", "10", "--max-epochs", "50", "--seed", "0"]


def pretrain_name(sr: str) -> str:
    return f"PK/{sr}_max_L60_s0"


def ft_name(sr: str) -> str:
    return f"PK/ft_{sr}_max_L60"


class DriverP(Driver):
    def __init__(self, peer: Path, rapp: Path, smoke: bool, device: str | None):
        super().__init__(peer, rapp, smoke, device)
        self.out = peer / "runs" / "PK"
        self.decision = self.out / "decision"

    def precheck(self) -> None:
        rule = self.rapp / RULE_REL
        if not rule.is_file() or not (self.rapp / "peak_study.py").is_file():
            raise SystemExit(f"{self.rapp}: no {RULE_REL} / peak_study.py; pull fyp-5g-network-slicing (lstm-train)")
        sha = hashlib.sha256(rule.read_bytes()).hexdigest()
        if sha != RULE_SHA256:
            raise SystemExit(f"rule sha256 {sha[:12]}… != frozen {RULE_SHA256[:12]}…: edited rule or wrong commit")
        g = lambda *a: subprocess.run(["git", *a], cwd=self.rapp, capture_output=True, text=True)  # noqa: E731
        committed = g("ls-files", "--error-unmatch", RULE_REL).returncode == 0 and not g(
            "status", "--porcelain", "--", RULE_REL).stdout.strip()
        if not committed:
            if not self.smoke:
                raise SystemExit("the peak rule is not committed in the rApp repo: commit it first (freezes it)")
            log("smoke: the rule is not committed yet (the real run will refuse)")
        need = ["data/raw_v2/manifest.json"] + [f"runs/{s[3]}/config.json" for s in SERIES.values()]
        missing = [p for p in need if not (self.peer / p).is_file()]
        if missing:
            raise SystemExit(f"missing in {self.peer}: {missing} (pull mmtc-option-a)")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_peak_study.py",
                            "tests/test_target_study.py", "tests/test_mmtc_study.py"],
                           cwd=self.rapp, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"rApp tests failed:\n{r.stdout[-1500:]}{r.stderr[-500:]}")
        log("pre-checks passed: rule sha256 matches" + (" and is committed" if committed else "")
            + ", inputs present, rApp tests pass")

    def pstudy(self, *args: str) -> None:
        cmd = [sys.executable, "-W", "ignore", "peak_study.py", *args]
        log("peak_study.py " + " ".join(args))
        r = subprocess.run(cmd, cwd=self.rapp, capture_output=True, text=True)
        with (self.decision / "peak_study.log").open("a") as fh:
            fh.write(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        if r.returncode != 0:
            raise SystemExit(f"peak_study.py {args[0]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        print(r.stdout, end="", flush=True)

    def run_all(self) -> dict:
        self.precheck()
        self.decision.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        log("=== pre-training: peak target, MAE loss, lookback 60, 6 series ===")
        for sr, (sl, d, feat, _) in SERIES.items():
            self.train(pretrain_name(sr), [*PRETRAIN, "--direction", d, "--features", feat, "--slices", sl])
        log("=== stage F: lab fine-tunes ===")
        data = self.out / "finetune_dataset"
        if not (data / "manifest.json").is_file():
            self.pstudy("export", "--out", str(data))
        for sr, (sl, _, _, _) in SERIES.items():
            self.train(ft_name(sr), ["--data", str(data), "--init-from", f"runs/{pretrain_name(sr)}",
                                     "--slices", sl, *FINETUNE])
        log("=== stage V: peak val gains (report only) ===")
        self.pstudy("validate", "--peer", str(self.peer), "--data", str(data), "--out-dir", str(self.decision))
        val = json.loads((self.decision / "validation.json").read_text())
        result = {"schema": "target-peak-run/1", "rule_sha256": RULE_SHA256, "started_utc": started,
                  "smoke": self.smoke, "device": self.device or "train.py default",
                  "pretrained": [f"runs/{pretrain_name(sr)}" for sr in SERIES],
                  "finetuned": {f"runs/{ft_name(sr)}": f"runs/{pretrain_name(sr)}" for sr in SERIES},
                  "stage_V_peak_gain": {sr: e["val_gain"]["candidate"]["trio_mean"] for sr, e in val["series"].items()},
                  "next": "stage C on the new lab sessions: peak_study.py confirm, then peak_study.py combine",
                  "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "peer_git": git_state(self.peer), "rapp_git": git_state(self.rapp),
                  "environment": environment(), "train_seconds": self.timings}
        (self.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        log(f"summary: {(self.out / 'summary.json').relative_to(self.peer)}")
        return result


def smoke_copy(peer: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="peak_study_smoke_"))
    for item in ("train.py", "predictor.py", "confidence.py", "models", "prep", "data"):
        (tmp / item).symlink_to(peer / item)
    for run in {s[3] for s in SERIES.values()}:
        dst = tmp / "runs" / run
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(peer / "runs" / run)
    return tmp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("all",), default="all")
    ap.add_argument("--rapp", type=Path, required=True,
                    help="path to fyp-5g-network-slicing/rApp/horizon_pretraining (branch lstm-train)")
    ap.add_argument("--smoke", action="store_true", help="1-epoch dry run in a temporary copy")
    ap.add_argument("--device", default=None, help="passed to train.py (mps on the Mac, cuda on a GPU laptop)")
    a = ap.parse_args()
    rapp = a.rapp.resolve()
    if not a.smoke:
        DriverP(PEER, rapp, False, a.device).run_all()
        log("finished. Commit runs/PK/ (without finetune_dataset/*.parquet).")
        return
    tmp = smoke_copy(PEER)
    log(f"smoke run in {tmp}")
    try:
        DriverP(tmp, rapp, True, a.device).run_all()
        log("SMOKE OK: pre-training, fine-tuning and stage V ran end to end. Start the real run.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # removes the symlinks, never their targets


if __name__ == "__main__":
    main()
