"""mMTC options A2 and A3 (--study): lab fine-tune of the pre-trained 60 / 120 / 180 s mMTC models and the stage V pick (one command).

Rules: fyp-5g-network-slicing/rApp/horizon_pretraining/configs/mmtc_option_<a2|a3>_rule.json
(docs/MMTC_OPTION_A2_RULE.md, MMTC_OPTION_A3_RULE.md). A3 = A2 with MAE loss (--loss quantile --quantile 0.5)
and a val gate before stage C.
No pre-training: the bases are the deployed 60 s models (runs/E12, runs/E13) and option A's seed-0 120 / 180 s
models (runs/MMTC_A). Small enough for a laptop (a few minutes per model on Apple MPS or a CUDA GPU).

    # from the root of this repo (fyp-data-genaration)
    python experiments/mmtc_option_a2.py --study a3 --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining --smoke
    python experiments/mmtc_option_a2.py --study a3 --rapp <path>/fyp-5g-network-slicing/rApp/horizon_pretraining

Steps:
  F  export the stage F dataset (10 lab sessions of 2026-12-04, rule split), fine-tune 2 directions x 3 lookbacks,
     calibrate confidence on the lab val split
  V  mmtc_study.py a2-select: score the 3 fine-tuned models per direction on the lab val split; pick the lowest
     trio-mean MAE. No gate: stage C on NEW lab sessions decides (mmtc_study.py a2-confirm, later).

The real run refuses to start unless the A2 rule is committed unchanged in the rApp repo (that is what freezes it).
Outputs under runs/MMTC_A2/ or runs/MMTC_A3/. Resumable like option A's driver. --smoke: 1 epoch, 2 traces, temporary copy, deleted.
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
from mmtc_option_a import FT_ARGS, Driver, environment, git_state, log  # noqa: E402

PEER = Path(__file__).resolve().parents[1]
RULE_SHA256 = {"a2": "e0cdd4b4b9f595e5116dde30cf6560db0a350a4a9b6feb680b610be7eab8daef",
               "a3": "7ee252b8356fa71f422d3e0f5fa6ac85e86677cee6d49b1f668c6a6754d7b1eb"}
EXTRA_FT_ARGS = {"a2": [], "a3": ["--loss", "quantile", "--quantile", "0.5"]}
DIRECTIONS = ("dl", "ul")
LOOKBACKS = (60, 120, 180)
BASES = {60: {"dl": "E12/predp_final_point_s0", "ul": "E13/predp_ul_point_s0"},
         120: {"dl": "MMTC_A/mmtc_dl_L120_s0", "ul": "MMTC_A/mmtc_ul_L120_s0"},
         180: {"dl": "MMTC_A/mmtc_dl_L180_s0", "ul": "MMTC_A/mmtc_ul_L180_s0"}}


class DriverA2(Driver):
    def __init__(self, peer: Path, rapp: Path, smoke: bool, device: str | None, study: str = "a2"):
        super().__init__(peer, rapp, smoke, device)
        self.study_id = study
        self.out = peer / "runs" / f"MMTC_{study.upper()}"
        self.decision = self.out / "decision"

    def ft_name(self, d: str, L: int) -> str:
        return f"MMTC_{self.study_id.upper()}/ft_mmtc_{d}_L{L}"

    def precheck(self) -> None:
        rule_rel = f"configs/mmtc_option_{self.study_id}_rule.json"
        rule_sha = RULE_SHA256[self.study_id]
        rule = self.rapp / rule_rel
        if not rule.is_file() or not (self.rapp / "mmtc_study.py").is_file():
            raise SystemExit(f"{self.rapp}: no {rule_rel}; pull fyp-5g-network-slicing (branch lstm-train)")
        sha = hashlib.sha256(rule.read_bytes()).hexdigest()
        if sha != rule_sha:
            raise SystemExit(f"{self.study_id.upper()} rule sha256 {sha[:12]}… != frozen {rule_sha[:12]}…: edited rule or wrong commit")
        g = lambda *a: subprocess.run(["git", *a], cwd=self.rapp, capture_output=True, text=True)  # noqa: E731
        committed = g("ls-files", "--error-unmatch", rule_rel).returncode == 0 and not g(
            "status", "--porcelain", "--", rule_rel).stdout.strip()
        if not committed:
            if not self.smoke:
                raise SystemExit(f"the {self.study_id.upper()} rule is not committed in the rApp repo: commit it first "
                                 "(that freezes it)")
            log(f"smoke: the {self.study_id.upper()} rule is not committed yet (the real run will refuse)")
        for L, by_dir in BASES.items():
            for run in by_dir.values():
                if not (self.peer / "runs" / run / "config.json").is_file():
                    raise SystemExit(f"missing base model runs/{run} (pull mmtc-option-a)")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_mmtc_study.py"], cwd=self.rapp,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"rApp tests/test_mmtc_study.py failed:\n{r.stdout[-1500:]}{r.stderr[-500:]}")
        log(f"pre-checks passed: {self.study_id.upper()} rule sha256 matches" + (" and is committed" if committed else "")
            + ", base models present, rApp tests pass")

    def run(self) -> dict:
        self.precheck()
        self.decision.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        log("=== stage F: lab fine-tune, 2 directions x lookback 60 / 120 / 180 ===")
        data = self.out / "finetune_dataset"
        if not (data / "manifest.json").is_file():
            self.study("export-finetune", "--out", str(data), "--study", self.study_id)
        runs = {}
        for d in DIRECTIONS:
            for L in LOOKBACKS:
                name = self.ft_name(d, L)
                self.train(name, ["--data", str(data), "--init-from", f"runs/{BASES[L][d]}", *FT_ARGS,
                                  *EXTRA_FT_ARGS[self.study_id]])
                self.calibrate(name, data)
                runs[f"{d}_L{L}"] = {"run": f"runs/{name}", "init_from": f"runs/{BASES[L][d]}"}
        log("=== stage V: pick one per direction on the lab val split ===")
        self.study("ft-select", "--study", self.study_id, "--peer", str(self.peer), "--data", str(data),
                   "--out-dir", str(self.decision))
        sel = json.loads((self.decision / "selection.json").read_text())
        winners = {d: sel["directions"][d]["winner_lookback_s"] for d in DIRECTIONS}
        result = {"schema": f"mmtc-option-{self.study_id}-run/1", "rule_sha256": RULE_SHA256[self.study_id], "started_utc": started,
                  "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "smoke": self.smoke,
                  "device": self.device or "train.py default", "peer_git": git_state(self.peer),
                  "rapp_git": git_state(self.rapp), "environment": environment(), "finetuned": runs,
                  "winners_stage_V": winners, "val_trio_mean_mae": {d: sel["directions"][d]["trio_mean_mae"]
                                                                    for d in DIRECTIONS},
                  "stage_V_gate": {d: sel["directions"][d].get("stage_V_gate") for d in DIRECTIONS},
                  "next": {d: sel["directions"][d]["next"] for d in DIRECTIONS},
                  "selection": f"{self.out.relative_to(self.peer)}/decision/selection.json",
                  "train_seconds": self.timings}
        (self.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
        for d in DIRECTIONS:
            log(f"{d.upper()}: stage V winner = lookback {winners[d]} s; val trio-mean MAE "
                f"{sel['directions'][d]['trio_mean_mae']}; next: {sel['directions'][d]['next']}")
        log(f"summary: {(self.out / 'summary.json').relative_to(self.peer)}")
        return result


def smoke_copy(peer: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="mmtc_option_a2_smoke_"))
    for item in ("train.py", "predictor.py", "confidence.py", "models", "prep", "data"):
        (tmp / item).symlink_to(peer / item)
    for by_dir in BASES.values():
        for run in by_dir.values():
            dst = tmp / "runs" / run
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(peer / "runs" / run)
    sel = peer / "runs/MMTC_A/decision/selection.json"   # option A's simulator scores, reported by a2-select
    if sel.is_file():
        (tmp / "runs/MMTC_A/decision").mkdir(parents=True, exist_ok=True)
        (tmp / "runs/MMTC_A/decision/selection.json").symlink_to(sel)
    return tmp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapp", type=Path, required=True,
                    help="path to fyp-5g-network-slicing/rApp/horizon_pretraining (branch lstm-train)")
    ap.add_argument("--study", choices=("a2", "a3"), default="a2", help="which frozen rule to run")
    ap.add_argument("--smoke", action="store_true", help="1-epoch dry run in a temporary copy; nothing is kept")
    ap.add_argument("--device", default=None, help="passed to train.py, e.g. mps on a Mac, cuda on a GPU laptop")
    a = ap.parse_args()
    rapp = a.rapp.resolve()
    if not a.smoke:
        DriverA2(PEER, rapp, False, a.device, a.study).run()
        log(f"finished. Commit runs/MMTC_{a.study.upper()}/ (without finetune_dataset/*.parquet).")
        return
    tmp = smoke_copy(PEER)
    log(f"smoke run in {tmp}")
    try:
        DriverA2(tmp, rapp, True, a.device, a.study).run()
        log(f"SMOKE OK: stage F and V ran end to end. Commit the {a.study.upper()} rule, then start the real run (without --smoke).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # removes the symlinks, never their targets


if __name__ == "__main__":
    main()
