"""Read synchronized camera triplets and verify the exact epoch order."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.io import decode_jpeg
from torchvision.transforms import InterpolationMode, Resize

from common import HERE, INDEX_HASH, digest

BATCH = 80
STEPS = 1071


class CameraTriplets:
    def __init__(self, work):
        info = json.loads((work / "archive.json").read_bytes())
        self.archive = Path(info["path"])
        stat = self.archive.stat()
        if (stat.st_size, stat.st_mtime_ns) != (info["size"], info["mtime_ns"]):
            raise ValueError("MARS archive changed. Re-run prepare.py --mars with the original file.")
        path = work / "mars.jsonl"
        if digest(path) != INDEX_HASH:
            raise ValueError("MARS index changed. Re-run prepare.py --mars.")
        with path.open(encoding="utf-8") as f:
            spans = [json.loads(line)["byte_ranges"] for line in f]
        # The archived index lists paper cameras 2, 3, 5 (archive 2, 0, 1).
        # The encoder always received the views in archive order 0, 1, 2.
        self.spans = np.asarray(spans, dtype=np.int64)[:, [1, 2, 0]]
        self.resize = Resize((410, 410), interpolation=InterpolationMode.NEAREST)
        self.stream = None

    def __len__(self):
        return len(self.spans)

    def __getitem__(self, index):
        if self.stream is None:
            self.stream = self.archive.open("rb")
        views = []
        for start, length in self.spans[index]:
            self.stream.seek(int(start))
            data = bytearray(self.stream.read(int(length)))
            if len(data) != length:
                raise IOError(f"Truncated JPEG at offset {start}")
            rgb = decode_jpeg(torch.frombuffer(data, dtype=torch.uint8), device="cpu")
            views.append(self.resize(rgb))
        return tuple(views)


def schedule(sampler_state):
    """Reproduce the loader and shuffle seed draws made after model initialization."""
    with (HERE / "splits/mars.csv").open(encoding="utf-8", newline="") as stream:
        keys = [json.dumps([f"clip{row['clip']}_cam{i}_frame{row['frame']}" for i in range(3)],
                           separators=(",", ":")).encode() for row in csv.DictReader(stream)]
    with (HERE / "results/pretraining.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(keys) != 85717 or [int(row["epoch"]) for row in records] != list(range(1, 41)):
        raise ValueError("Expected the complete MARS manifest and 40 reference epochs")
    sampler = torch.Generator().set_state(sampler_state)
    for row in records:
        torch.empty((), dtype=torch.int64).random_(generator=sampler)  # worker base seed
        seed = torch.empty((), dtype=torch.int64).random_(generator=sampler).item()
        order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed))[:STEPS * BATCH]
        indices = sha256(order.numpy().astype("<u4").tobytes()).hexdigest()
        batches = order.view(STEPS, BATCH).tolist()
        inputs = sha256()
        for batch in batches:
            inputs.update(b"[" + b",".join(keys[i] for i in batch) + b"]")
        if indices != row["index_order_sha256"] or inputs.hexdigest() != row["input_sha256"]:
            raise ValueError(f"Timestamp or camera order differs at epoch {row['epoch']}")
        yield int(row["epoch"]), batches, row
