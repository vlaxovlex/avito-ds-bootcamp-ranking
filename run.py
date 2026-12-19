"""Train or score the released Avito ranking ensemble"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from download import encoder

BASIC = "fixed lex lex_rel emb emb_rel session context intent words sequence"
EXPANDED = BASIC + " recal jumps"
SPECS = {
    "delay1": ("softbin", 1.65, 335, 92, "fixed lex emb session context words recal jumps"),
    "seq0": ("softbin", 1.3, 310, 36, BASIC),
    "boost": ("softbin", 1.3, 345, 45, EXPANDED),
    "xcorr": ("xgbgpu", 1.3, 420, 55, EXPANDED),
}


def execute(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--train", action="store_true", help="Fit the models from scratch (required for the first run)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Fit on days 0-3 and evaluate on day 4 before producing the submission",
    )
    parser.add_argument("--cpu", action="store_true", help="Train XGBoost on CPU")
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Only after preparing features on these exact data",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Additionally extract validation features one search at a time",
    )
    parser.add_argument(
        "--shift", action="store_true", help="Additional temporal check on day 3, fitted on 0-2"
    )
    args = parser.parse_args()
    if args.isolated and not args.validate:
        parser.error("--isolated requires --validate")
    if not Path("ensemble.json").exists():
        parser.error("Run in the unzipped code directory")
    cfg = json.loads(Path("ensemble.json").read_text(encoding="utf8"))
    if not args.reuse_features:
        encoder()
        execute("prepare.py", args.data)
        for script in (
            "make_lexical",
            "emb",
            "fixed",
            "session",
            "thin",
            "context",
            "intent",
            "words",
            "sequence",
            "recal",
            "jumps",
        ):
            execute(script + ".py")

    execute("rerank.py")
    execute(
        "lexprior.py",
        8,
        *([] if args.train else ["--pretrained"]),
        *([4] if args.validate else []),
        *([3] if args.shift else []),
    )
    execute("refine.py", 8, *(["--train"] if args.train else []))
    execute("moretitles.py", args.data)
    execute("buyer.py", "test")

    def fit(day, name):
        if name.startswith("deep"):
            epochs, seed = 7, 323
            execute("neural.py", day, epochs, name + ("d3" if day == 3 else ""), seed)
            return
        objective, w, n, seed, packs = SPECS[name]
        if args.cpu and objective == "xgbgpu":
            objective = "xgb"
        execute(
            "fit2.py", day, objective, w, n, seed, name + ("d3" if day == 3 else ""), *packs.split()
        )

    if args.validate:
        for name in cfg["models"]:
            fit(4, name)
        execute("link_report.py")
        execute("repeats.py")
        execute("probe.py", *cfg["models"])
        execute("buyer.py", "val")
        execute("refine.py", 4)
        execute("benchmark.py")
        execute("stress.py")
        execute("audit.py")
        execute("domain.py")
        if args.isolated:
            execute("isolated.py", args.data)
    if args.shift:
        for name in cfg["models"]:
            fit(3, name)
        execute("moretitles.py", args.data, "--shift")
        execute("buyer.py", "day3")
        execute("d3score.py", "--make-context")
    if args.train:
        for name in cfg["models"]:
            fit(5, name)
    execute("predict_batch.py")
    execute("submit.py", args.data, args.destination)


if __name__ == "__main__":
    main()
