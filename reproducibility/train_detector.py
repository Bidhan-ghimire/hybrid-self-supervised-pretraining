"""Transfer an epoch-40 backbone and train the fixed 116/174 YOLOv8l detector."""

from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from common import activate, check_loader, cli, digest, field_data, write_json

LAYER = re.compile(r"model\.(?:wrapped\.)?(\d+)\.")
SLICE = re.compile(r"\.slice_norm_(\d+)\.")


def backbone(state):
    return {k: v for k, v in state.items() if LAYER.match(k) and int(LAYER.match(k)[1]) < 10}


def tensor_digest(state):
    h = sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        h.update(f"{name}\0{array.dtype}\0{array.shape}\0".encode())
        h.update(array.tobytes())
    return h.hexdigest()


def convert(repo, checkpoint, experiment):
    """Expand two BN slices into four detector slots. Leave the fresh neck/head intact."""
    import torch
    import yaml
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import init_seeds

    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if artifact["epoch"] != 40 or artifact["experiment"] != experiment:
        raise ValueError("This detector requires the matching epoch-40 backbone")
    trained = artifact["backbone"]
    architecture = repo / "data/01_raw/yolov8l.yml"
    cfg = yaml.safe_load(architecture.read_text(encoding="utf-8"))
    cfg["scale"] = "l"
    init_seeds(42, deterministic=True)
    model = DetectionModel(cfg, verbose=False)
    mapped, used = {}, set()
    for name, reference in backbone(model.state_dict()).items():
        key = SLICE.sub(lambda m: f".slice_norm_{int(m[1]) // 2}.", name)
        tensor = trained[key]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ValueError(f"Incompatible encoder tensor {key}")
        used.add(key)
        mapped[name] = tensor
    if used != set(trained) or len(used) != 561 or len(mapped) != 1071:
        raise ValueError("Incomplete backbone transfer")
    model.load_state_dict(mapped, strict=False)
    return architecture, model, tensor_digest(mapped)


def fit(work, experiment, check_only):
    if check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    repo = activate(work, "detector")
    import torch
    from ultralytics import YOLO
    from ultralytics.data import utils
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import downloads

    run = work / "runs" / experiment
    if not check_only and (run / "detector").exists():
        raise FileExistsError("Detector output exists. Use a fresh work directory or archive the earlier fit.")
    data = field_data(work)
    path = run / "backbone.pt"
    architecture, converted, expected = convert(repo, path, experiment)
    history = []
    initial = {}

    class Checked(Exception):
        """End the CPU setup check before the training loop."""

    class StudyTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            # This fork otherwise doubles validation batch size.
            size = 8 if mode == "val" else batch_size
            return super().get_dataloader(dataset_path, size, rank, mode)

        def validate(self):
            metrics, fitness = super().validate()
            validator = self.validator
            if validator.seen != 174 or int(validator.nt_per_class.sum()) != 10153:
                raise RuntimeError("Incomplete validation epoch")
            ap50, ap = float(validator.metrics.box.map50), float(validator.metrics.box.map)
            if float(fitness) != round(0.1 * ap50 + 0.9 * ap, 5):
                raise RuntimeError("Unexpected checkpoint selection rule")
            history.append(dict(epoch=self.epoch + 1, fitness=float(fitness), ap50=ap50, ap50_95=ap))
            write_json(run / "epochs.json", history)
            return metrics, fitness

    def verify(trainer):
        state = trainer.model.state_dict()
        lower = backbone(state)
        params = backbone(dict(trainer.model.named_parameters()))
        if tensor_digest(lower) != expected or not params or any(p.requires_grad for p in params.values()):
            raise RuntimeError("The trainer changed or unfroze the transferred backbone")
        check_loader(trainer.train_loader, "train")
        check_loader(trainer.test_loader, "val")
        if type(trainer.optimizer).__name__ != "AdamW" or len(trainer.train_loader) != 15:
            raise RuntimeError("Unexpected optimizer or batch count")
        initial.update(parameters=tensor_digest(params),
                       neck_head=tensor_digest({k: v for k, v in state.items() if k not in lower}),
                       bn={k: int(v) for k, v in lower.items() if k.endswith(".num_batches_tracked")})
        if check_only:
            with torch.inference_mode():
                inputs = next(iter(trainer.test_loader))["img"][:4].float() / 255
                predictions = trainer.model.eval()(inputs)[0]
                if predictions.shape[:2] != (4, 5) or not torch.isfinite(predictions).all():
                    raise RuntimeError("One-class detector forward check failed")
            print("Verified the backbone, frozen weights, AdamW, both loaders and a CPU forward pass.")
            print("Backbone:", expected, "Fresh neck/head:", initial["neck_head"])
            raise Checked()

    def verify_end(trainer):
        state = backbone(trainer.model.state_dict())
        if tensor_digest(backbone(dict(trainer.model.named_parameters()))) != initial["parameters"]:
            raise RuntimeError("Frozen weights changed")
        if len(initial["bn"]) != 204 or any(int(state[k]) - n != 1500 for k, n in initial["bn"].items()):
            raise RuntimeError("Expected one running-statistics update per batch for all backbone BN layers")

    with TemporaryDirectory(prefix="cotton-transfer-") as directory:
        # A filename is essential. Passing a module skips the fork's checkpoint transfer.
        temp = Path(directory) / "converted.pt"
        torch.save({"model": converted}, temp)
        del converted
        model = YOLO(str(architecture), task="detect").load(str(temp))
        model.add_callback("on_pretrain_routine_end", verify)
        model.add_callback("on_train_end", verify_end)
        # The original run skipped the optional YOLOv8n download during AMP setup.
        with patch.object(utils, "check_font", return_value=None), \
             patch.object(downloads, "safe_download", side_effect=ConnectionError("Offline study")):
            try:
                model.train(trainer=StudyTrainer, data=str(data), project=directory if check_only else str(run),
                            name="detector", exist_ok=True, epochs=100, imgsz=640, batch=8, workers=0,
                            device="cpu" if check_only else "0", freeze=10, seed=42, cache="ram",
                            amp=True, val=True, save=True, plots=False, verbose=False)
            except Checked:
                return
    if [row["epoch"] for row in history] != list(range(1, 101)):
        raise RuntimeError("Expected 100 complete validation epochs")
    best = max(history, key=lambda row: (row["fitness"], row["epoch"]))
    weights = run / "detector/weights/best.pt"
    header = torch.load(weights, map_location="cpu", weights_only=False)
    if (header["train_results"]["epoch"] != list(range(1, best["epoch"] + 1))
            or header["train_metrics"]["fitness"] != best["fitness"]):
        raise RuntimeError("Saved best.pt does not match the selected epoch")
    write_json(run / "selection.json", dict(experiment=experiment, epoch=best["epoch"],
               fitness=best["fitness"], best_pt_sha256=digest(weights), backbone_sha256=digest(path),
               transferred=expected, neck_head=initial["neck_head"]))
    print(f"Selected epoch {best['epoch']}: {weights}")


if __name__ == "__main__":
    parser = cli(__doc__)
    parser.add_argument("--check", action="store_true", help="CPU setup and forward pass only")
    args = parser.parse_args()
    fit(args.work.resolve(), args.experiment, args.check)
