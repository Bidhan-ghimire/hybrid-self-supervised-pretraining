"""Run the four studies sequentially or compare the four completed FP32 reports."""

import csv
import json
import subprocess
import sys

from common import EXPERIMENTS, HERE, cli, digest


def selection(run):
    info = json.loads((run / "selection.json").read_bytes())
    if (info["experiment"] != run.name
            or info["backbone_sha256"] != digest(run / "backbone.pt")
            or info["best_pt_sha256"] != digest(run / "detector/weights/best.pt")):
        raise ValueError(f"{run.name} has mismatched checkpoints")
    return info


def compare(work):
    with (HERE / "results/best.csv").open(encoding="utf-8", newline="") as stream:
        reference = {(r["method"], int(r["mask_percent"])): r for r in csv.DictReader(stream)}
    rows = []
    for name, masking in EXPERIMENTS.items():
        run = work / "runs" / name
        chosen = selection(run)
        result = json.loads((run / "validation.json").read_bytes())
        if (result["experiment"] != name or result["images"] != 174 or result["dtype"] != "float32"
                or result["best_pt_sha256"] != chosen["best_pt_sha256"] or result["epoch"] != chosen["epoch"]):
            raise ValueError(f"{name} report does not match the selected detector")
        method = name.rstrip("0123456789")
        original = reference[method, masking]
        if name == "simclr":
            baseline = result["ap50"]
        rows.append(dict(experiment=name, epoch=result["epoch"], device=result["device"],
                         precision=result["precision"], recall=result["recall"], ap50=result["ap50"],
                         gain_pp=100 * (result["ap50"] - baseline), ap50_95=result["ap50_95"],
                         delta_vs_archived_ap50_pp=100 * (result["ap50"] - float(original["ap50"]))))
    path = work / "comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Experiment    Epoch  Precision  Recall    AP50   Gain (pp)  AP50-95")
    for row in rows:
        print(f"{row['experiment']:<13} {row['epoch']:>4}  {row['precision']:>9.2%}  {row['recall']:>6.2%}  "
              f"{row['ap50']:>6.2%}  {row['gain_pp']:>9.2f}  {row['ap50_95']:>7.2%}")
    print(path)


def main():
    parser = cli(__doc__, experiment=False)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Reuse completed stages and resume SSL by epoch")
    mode.add_argument("--compare-only", action="store_true", help="Summarize existing validation reports")
    mode.add_argument("--check", action="store_true", help="Only run CPU pretraining checks for all four methods")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.compare_only:
        compare(work)
        return

    for name in EXPERIMENTS:
        run = work / "runs" / name
        base = ["--experiment", name, "--work", str(work)]

        def execute(script, *extra):
            print(f"\n{name} / {script}", flush=True)
            subprocess.run([sys.executable, str(HERE / script), *base, *extra], check=True)

        if args.check:
            execute("pretrain.py", "--check")
            continue
        if not args.resume or not (run / "backbone.pt").exists():
            resume = ["--resume"] if args.resume and (run / "pretraining.pt").exists() else []
            execute("pretrain.py", "--workers", str(args.workers), *resume)
        if not args.resume or not (run / "selection.json").exists():
            execute("train_detector.py")
        selection(run)
        if not args.resume or not (run / "validation.json").exists():
            execute("evaluate.py")
    if not args.check:
        compare(work)


if __name__ == "__main__":
    main()
