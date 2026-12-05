"""Target-form study (point vs average-demand forecasts, all slices): pre-training and lab fine-tuning.

Rule: fyp-5g-network-slicing/rApp/horizon_pretraining/configs/target_form_rule.json (docs/TARGET_FORM_STUDY_RULE.md).

    # teammate's GPU laptop: 10 pre-trainings (eMBB DL/UL, URLLC DL/UL, mMTC UL x average target x lookback 60/180)
    python experiments/target_study.py --stage pretrain --rapp <path>/rApp/horizon_pretraining --smoke
    python experiments/target_study.py --stage pretrain --rapp <path>/rApp/horizon_pretraining
    # this Mac, after the pre-trained runs are pushed: 14 lab fine-tunes + stage V pick
    python experiments/target_study.py --stage finetune --rapp <path>/rApp/horizon_pretraining --device mps

Point candidates: the deployed component fine-tuned with MAE loss (mMTC UL: option A3's winner, fixed). Average
candidates: pre-trained with --target mean and MAE loss, then fine-tuned. The real run refuses to start unless the
rule is committed unchanged. Outputs under runs/TGT/. Resumable: finished trainings (metrics.json) are skipped.
--smoke runs both stages with 1-epoch models in a temporary copy and deletes it.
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
RULE_REL = "configs/target_form_rule.json"
RULE_SHA256 = "a129e729e05f2f4698a31c346730cbca962ffcd18a78c9473228b0d4cfba739c"
SERIES = {  # series: (slice, direction, features, deployed run)
    "embb_dl": ("embb", "dl", "uni", "E16/predp_embb_dl_q55_s0"),
    "embb_ul": ("embb", "ul", "uni", "E16/predp_embb_ul_q60_s0"),
    "urllc_dl": ("urllc", "dl", "pair", "LAB/2026-12-04/ft_E14__predp_dl_pair_s0"),
    "urllc_ul": ("urllc", "ul", "uni", "E13/predp_ul_point_s0"),
    "mmtc_ul": ("mmtc", "ul", "uni", "E13/predp_ul_point_s0"),
}
LOOKBACKS = (60, 180)
MMTC_UL_POINT = "MMTC_A3/ft_mmtc_ul_L120"
MAE = ["--loss", "quantile", "--quantile", "0.5"]
PRETRAIN = ["--data", "data/raw_v2", "--model", "predp", "--horizon-mode", "all", "--hidden", "64", "--dropout", "0",
            "--lr", "0.001", "--batch-size", "32", "--max-epochs", "200", "--patience", "20", "--median-filter", "0",
            "--target-mode", "level", "--target", "mean", *MAE, "--seed", "0"]
FINETUNE = ["--lr", "0.0001", "--patience", "10", "--max-epochs", "50", "--seed", "0"]


def pretrain_name(sr: str, L: int) -> str:
    return f"TGT/{sr}_mean_L{L}_s0"


def ft_name(sr: str, form: str, L: int) -> str:
    return f"TGT/ft_{sr}_{form}_L{L}"


class DriverT(Driver):
    def __init__(self, peer: Path, rapp: Path, smoke: bool, device: str | None):
        super().__init__(peer, rapp, smoke, device)
        self.out = peer / "runs" / "TGT"
        self.decision = self.out / "decision"

    def precheck(self, stage: str) -> None:
        rule = self.rapp / RULE_REL
        if not rule.is_file() or not (self.rapp / "target_study.py").is_file():
            raise SystemExit(f"{self.rapp}: no {RULE_REL} / target_study.py; pull fyp-5g-network-slicing (lstm-train)")
        sha = hashlib.sha256(rule.read_bytes()).hexdigest()
        if sha != RULE_SHA256:
            raise SystemExit(f"rule sha256 {sha[:12]}… != frozen {RULE_SHA256[:12]}…: edited rule or wrong commit")
        g = lambda *a: subprocess.run(["git", *a], cwd=self.rapp, capture_output=True, text=True)  # noqa: E731
        committed = g("ls-files", "--error-unmatch", RULE_REL).returncode == 0 and not g(
            "status", "--porcelain", "--", RULE_REL).stdout.strip()
        if not committed:
            if not self.smoke:
                raise SystemExit("the target-form rule is not committed in the rApp repo: commit it first (freezes it)")
            log("smoke: the rule is not committed yet (the real run will refuse)")
        need = ["data/raw_v2/manifest.json"] + [f"runs/{s[3]}/config.json" for s in SERIES.values()]
        if stage in ("finetune", "all"):
            need.append(f"runs/{MMTC_UL_POINT}/config.json")
        if stage == "finetune":
            need += [f"runs/{pretrain_name(sr, L)}/metrics.json" for sr in SERIES for L in LOOKBACKS]
        missing = [p for p in need if not (self.peer / p).is_file()]
        if missing:
            raise SystemExit(f"missing in {self.peer}: {missing} (pull mmtc-option-a)")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_target_study.py",
                            "tests/test_mmtc_study.py"], cwd=self.rapp, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"rApp tests failed:\n{r.stdout[-1500:]}{r.stderr[-500:]}")
        log("pre-checks passed: rule sha256 matches" + (" and is committed" if committed else "")
            + ", inputs present, rApp tests pass")

    def tstudy(self, *args: str) -> None:
        cmd = [sys.executable, "-W", "ignore", "target_study.py", *args]
        log("target_study.py " + " ".join(args))
        r = subprocess.run(cmd, cwd=self.rapp, capture_output=True, text=True)
        with (self.decision / "target_study.log").open("a") as fh:
            fh.write(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        if r.returncode != 0:
            raise SystemExit(f"target_study.py {args[0]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        print(r.stdout, end="", flush=True)

    def pretrain(self) -> None:
        log("=== pre-training: average-demand target, MAE loss, 5 series x lookback 60 / 180 ===")
        for sr, (sl, d, feat, _) in SERIES.items():
            for L in LOOKBACKS:
                self.train(pretrain_name(sr, L), [*PRETRAIN, "--direction", d, "--features", feat, "--slices", sl,
                                                  "--lookback", str(L)])

    def finetune(self) -> dict:
        log("=== stage F: lab fine-tunes (point: deployed + MAE; average: the pre-trained runs) ===")
        data = self.out / "finetune_dataset"
        if not (data / "manifest.json").is_file():
            self.tstudy("export", "--out", str(data))
        runs = {}
        for sr, (sl, _, _, dep) in SERIES.items():
            if sr != "mmtc_ul":
                name = ft_name(sr, "point", 60)
                self.train(name, ["--data", str(data), "--init-from", f"runs/{dep}", "--slices", sl, *FINETUNE, *MAE])
                runs[name] = f"runs/{dep}"
            for L in LOOKBACKS:
                name = ft_name(sr, "mean", L)
                self.train(name, ["--data", str(data), "--init-from", f"runs/{pretrain_name(sr, L)}", "--slices", sl,
                                  *FINETUNE])
                runs[name] = f"runs/{pretrain_name(sr, L)}"
        log("=== stage V: better average lookback per series (lab val split) ===")
        self.tstudy("select", "--peer", str(self.peer), "--data", str(data), "--out-dir", str(self.decision))
        return runs

    def run_stage(self, stage: str) -> dict:
        self.precheck(stage)
        self.decision.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        result = {"schema": "target-form-run/1", "stage": stage, "rule_sha256": RULE_SHA256, "started_utc": started,
                  "smoke": self.smoke, "device": self.device or "train.py default"}
        if stage in ("pretrain", "all"):
            self.pretrain()
            result["pretrained"] = [f"runs/{pretrain_name(sr, L)}" for sr in SERIES for L in LOOKBACKS]
        if stage in ("finetune", "all"):
            result["finetuned"] = self.finetune()
            sel = json.loads((self.decision / "selection.json").read_text())
            result["stage_V"] = {sr: {"mean_lookback_s": e["mean_lookback_s"], "mean_trio_mae": e["mean_trio_mae"]}
                                 for sr, e in sel["series"].items()}
            result["next"] = ("stage C on the new lab sessions: target_study.py confirm --sessions "
                              "lab/confirm_sessions_mmtc.json --out-dir <peer>/runs/TGT/decision")
        result.update({"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "peer_git": git_state(self.peer), "rapp_git": git_state(self.rapp),
                       "environment": environment(), "train_seconds": self.timings})
        (self.out / f"summary_{stage}.json").write_text(json.dumps(result, indent=1) + "\n")
        log(f"summary: {(self.out / f'summary_{stage}.json').relative_to(self.peer)}")
        return result


def smoke_copy(peer: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="target_study_smoke_"))
    for item in ("train.py", "predictor.py", "confidence.py", "models", "prep", "data"):
        (tmp / item).symlink_to(peer / item)
    for run in {s[3] for s in SERIES.values()} | {MMTC_UL_POINT}:
        dst = tmp / "runs" / run
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(peer / "runs" / run)
    return tmp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    ap.add_argument("--rapp", type=Path, required=True,
                    help="path to fyp-5g-network-slicing/rApp/horizon_pretraining (branch lstm-train)")
    ap.add_argument("--smoke", action="store_true", help="1-epoch dry run of BOTH stages in a temporary copy")
    ap.add_argument("--device", default=None, help="passed to train.py (cuda on the GPU laptop, mps on the Mac)")
    a = ap.parse_args()
    rapp = a.rapp.resolve()
    if not a.smoke:
        DriverT(PEER, rapp, False, a.device).run_stage(a.stage)
        log(f"finished stage {a.stage}. Commit runs/TGT/ (without finetune_dataset/*.parquet).")
        return
    tmp = smoke_copy(PEER)
    log(f"smoke run (pretrain + finetune) in {tmp}")
    try:
        DriverT(tmp, rapp, True, a.device).run_stage("all")
        log(f"SMOKE OK: pre-training, fine-tuning and stage V ran end to end. Start the real --stage {a.stage} run.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # removes the symlinks, never their targets


if __name__ == "__main__":
    main()
