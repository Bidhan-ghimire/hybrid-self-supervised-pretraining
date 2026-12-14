"""Score one detector's best.pt in FP32 on the 174 validation images."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from common import activate, check_loader, cli, digest, field_data, write_json


def main():
    parser = cli(__doc__)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    parser.add_argument("--checkpoint", type=Path, help="Optional trusted best.pt from this experiment")
    args = parser.parse_args()
    work = args.work.resolve()
    run = work / "runs" / args.experiment
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    activate(work, "detector")
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.data import utils

    data = field_data(work)
    path = (args.checkpoint or run / "detector/weights/best.pt").resolve()
    checksum = digest(path)
    epoch = None
    if args.checkpoint is None:
        info = json.loads((run / "selection.json").read_bytes())
        if checksum != info["best_pt_sha256"] or info["experiment"] != args.experiment:
            raise ValueError("Checkpoint does not match the completed detector run")
        epoch = info["epoch"]

    validator = DetectionValidator(save_dir=run / "validation", args=dict(
        data=str(data), task="detect", mode="val", split="val", batch=8, imgsz=640,
        device=args.device, workers=0, conf=0.001, iou=0.7, max_det=300,
        half=False, rect=True, plots=False, verbose=False))
    # This fork checks for a plotting font even when no plots are requested.
    with patch.object(utils, "check_font", return_value=None):
        validator(model=str(path))
    check_loader(validator.dataloader, "val")
    if validator.seen != 174 or int(validator.nt_per_class.sum()) != 10153 or validator.args.half:
        raise RuntimeError("The final evaluation must cover all 174 images and 10,153 unique boxes in FP32")
    metrics = validator.metrics.box
    report = dict(experiment=args.experiment, best_pt_sha256=checksum, epoch=epoch,
                  device=str(validator.device), images=int(validator.seen), dtype="float32",
                  precision=float(metrics.mp), recall=float(metrics.mr),
                  ap50=float(metrics.map50), ap50_95=float(metrics.map))
    target = run / ("external_validation.json" if args.checkpoint else "validation.json")
    write_json(target, report)
    print(f"{args.experiment}: AP50 {report['ap50']:.4%}, AP50-95 {report['ap50_95']:.4%}")
    print(target)


if __name__ == "__main__":
    main()
