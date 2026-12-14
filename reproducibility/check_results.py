"""Check the study manifests, detector checkpoint selection, and Table 1."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = {
    ("simclr", "0"): "Contrastive learning only (SimCLR)",
    ("separate", "50"): "Hybrid, separate masked view",
    ("shared", "30"): "Hybrid, shared masked view",
    ("shared", "50"): "Hybrid, shared masked view",
}
# Digests from the original data selection and detector runs. Normalize line
# endings in the published lists only. Images and annotations are byte-exact.
LIST_HASHES = {
    "mars.csv": "a2ba6472eb511918fed5df028f6495dc7f7a3b18bad79b6e1be0212535a615bc",
    "train.txt": "dc30285b9cddf39032982297943ac180c4ee3777541403766eadc44e66673005",
    "val.txt": "b43c2316ffaa639a0decb46ddbe9957caf111985953a656d603dbca4883c0b72",
}
TAN_HASHES = {
    "train.txt": "7dec83f689cb7e0cd4e22a6b43efaf3fd358c9db8a74c420eef8dea1301f49af",
    "val.txt": "ba56620adfc5d513c1c2863ab80b0c52af56772339f2e4021ed53fdadb52d944",
}


def check_data(tan):
    for filename, expected in LIST_HASHES.items():
        text = (HERE / "splits" / filename).read_text(encoding="utf-8")
        if sha256(text.encode()).hexdigest() != expected:
            raise ValueError(f"{filename} differs from the study list")
        count = len(text.splitlines()) - int(filename == "mars.csv")
        print(f"{filename}: {count:,} entries verified")
        if tan is None or filename not in TAN_HASHES:
            continue
        digest = sha256()
        for name in text.splitlines():
            image = tan / name
            label = tan / "labels" / (image.stem + ".txt")
            digest.update(image.stem.encode() + b"\0")
            digest.update(sha256(image.read_bytes()).digest())
            digest.update(sha256(label.read_bytes()).digest())
        if digest.hexdigest() != TAN_HASHES[filename]:
            raise ValueError(f"Images or annotations differ for {filename}")
        print(f"  {count} images and annotations verified")


def records(filename):
    with (HERE / "results" / filename).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            yield (row["method"], row["mask_percent"]), row


def selected_epochs():
    scores = {key: {} for key in METHODS}
    for key, row in records("epochs.csv"):
        epoch = int(row["epoch"])
        fitness = round(0.1 * float(row["ap50"]) + 0.9 * float(row["ap50_95"]), 5)
        if key not in scores or epoch in scores[key] or fitness != float(row["fitness"]):
            raise ValueError(f"Invalid validation record for {key} at epoch {epoch}")
        scores[key][epoch] = fitness
    selected = {}
    for key, history in scores.items():
        if set(history) != set(range(1, 101)):
            raise ValueError(f"Expected epochs 1 through 100 for {key}")
        # The detector saves the last checkpoint tied for highest fitness.
        selected[key] = max((score, epoch) for epoch, score in history.items())[1]
    return selected


def table_rows():
    epochs = selected_epochs()
    evaluations = list(records("best.csv"))
    if len(evaluations) != len(METHODS) or set(dict(evaluations)) != set(METHODS):
        raise ValueError("Expected one FP32 evaluation per experiment")
    best = dict(evaluations)
    baseline = float(best["simclr", "0"]["ap50"])
    for key, name in METHODS.items():
        row = best[key]
        if int(row["epoch"]) != epochs[key]:
            raise ValueError(f"{key} should use epoch {epochs[key]}")
        precision, recall, ap50, ap = (
            float(row[field]) for field in ("precision", "recall", "ap50", "ap50_95")
        )
        gain = "—" if key[0] == "simclr" else f"{100 * (ap50 - baseline):+.2f}"
        yield [name, key[1] + "%", f"{precision:.2%}", f"{recall:.2%}",
               f"{ap50:.2%}", gain, f"{ap:.2%}"]


def check_table():
    readme = (HERE.parent / "README.md").read_text(encoding="utf-8")
    section = readme.split("**Table 1.", 1)[-1].split("\n## ", 1)[0]
    table = [line for line in section.splitlines() if line.startswith("|")]
    published = [[cell.strip().replace("**", "") for cell in line.split("|")[1:-1]]
                 for line in table[2:]]
    computed = list(table_rows())
    for row in computed:
        print(" | ".join(row))
    if published != computed:
        raise ValueError("Table 1 differs from the archived evaluations shown above")
    print("All four checkpoint selections and Table 1 verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tan", type=Path, help="Tan's extracted image_dataset directory")
    args = parser.parse_args()
    try:
        check_data(args.tan)
        check_table()
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Check failed: {exc}\n")
