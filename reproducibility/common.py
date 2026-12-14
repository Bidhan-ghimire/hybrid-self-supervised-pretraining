"""Paths and pinned upstream sources shared by the four cotton experiments."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = {"simclr": 0, "separate50": 50, "shared30": 30, "shared50": 50}
REMOTE = "https://github.com/UGA-BSAIL/self-supervised-learning.git"
REVISIONS = {
    "ssl": "5b864af84a9fedd81d009018c6ac986438eac07e",
    "detector": "b74faa2a43f23f3ebc0b359cae0019bf3c8260e0",
}
SOURCE_PATHS = ("external/ultralytics/ultralytics", "data/01_raw/yolov8l.yml",
                "src/self_supervised/__init__.py", "src/self_supervised/pipelines/__init__.py",
                "src/self_supervised/pipelines/representation_model.py",
                "src/self_supervised/pipelines/train_simclr/losses.py")
INDEX_HASH = "2490894bc0b8d4e4b1203fd777b5e4ea608f1d138ce78ae4564bbed972752266"


def cli(description, experiment=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--work", type=Path, default=HERE / "work",
                        help="Shared working directory (default: reproducibility/work)")
    if experiment:
        parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    return parser


def digest(path, algorithm=sha256):
    result = algorithm()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def source(work, stage):
    repo = work / "upstream" / stage
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Missing {repo}. Run prepare.py first.")
    git = ["git", "-C", str(repo)]
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if revision != REVISIONS[stage]:
        raise ValueError(f"Expected {REVISIONS[stage]} in {repo}, found {revision}")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", *SOURCE_PATHS], check=True)
    return repo


def activate(work, stage):
    """Load only the selected fork in this Python process. Keep its settings local."""
    import yaml

    repo = source(work, stage)
    config = work / "settings" / stage
    config.mkdir(exist_ok=True, parents=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      MPLCONFIGDIR=str(config / "matplotlib"), MPLBACKEND="Agg",
                      WANDB_MODE="disabled", DO_NOT_TRACK="1")
    settings = dict(settings_version="0.0.4", datasets_dir=str(work / "data"),
                    weights_dir=str(work / "weights"), runs_dir=str(work / "runs"),
                    uuid="offline-cotton-study", api_key="", openai_api_key="")
    for key in ("sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune",
                "raytune", "tensorboard", "wandb"):
        settings[key] = False
    (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    fork = repo / "external" / "ultralytics"
    sys.path[:0] = [str(fork), str(repo / "src")]
    import torch
    import ultralytics

    if not Path(ultralytics.__file__).resolve().is_relative_to(fork.resolve()):
        raise RuntimeError("A different Ultralytics installation was loaded. Use a fresh process.")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    return repo


def field_data(work):
    """Verify the original split contents before any detector fit or evaluation."""
    from check_results import check_data
    import yaml

    root = work / "data"
    check_data(root)
    for role in ("train", "val"):
        name = role + ".txt"
        if (root / name).read_text("utf-8") != (HERE / "splits" / name).read_text("utf-8"):
            raise ValueError(f"Changed local split {name}. Run prepare.py again.")
    data = root / "bolls.yaml"
    data.write_text(yaml.safe_dump({"path": str(root.resolve()), "train": "train.txt",
                                    "val": "val.txt", "names": {0: "cotton_boll"}}), encoding="utf-8")
    return data


def check_loader(loader, role):
    expected = sorted(Path(name).name for name in
                      (HERE / "splits" / (role + ".txt")).read_text("utf-8").splitlines())
    actual = sorted(Path(name).name for name in loader.dataset.im_files)
    boxes = sum(len(label["cls"]) for label in loader.dataset.labels)
    if expected != actual or loader.batch_size != 8 or boxes != {"train": 7287, "val": 10153}[role]:
        raise RuntimeError(f"Detector loaded different {role} images, labels or batch size")
