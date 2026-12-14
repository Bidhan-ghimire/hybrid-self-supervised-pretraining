"""Fetch the two upstream revisions, index MARS, and copy the fixed detector split."""

import csv
from hashlib import md5
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

from check_results import check_data
from common import (HERE, INDEX_HASH, REMOTE, REVISIONS, SOURCE_PATHS, cli,
                    digest, field_data, source, write_json)

MARS_MD5 = "0c2fff62121cd76679540ef6db568e5b"
MEMBER = re.compile(r"clip(\d+)_cam([012])_frame(\d+)\.jpg")


def fetch(work, stage):
    repo = work / "upstream" / stage
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        if any(repo.iterdir()):
            raise FileExistsError(f"Choose an empty source directory: {repo}")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        git = ["git", "-C", str(repo)]
        subprocess.run(git + ["remote", "add", "origin", REMOTE], check=True)
    git = ["git", "-C", str(repo)]
    if subprocess.run(git + ["rev-parse", "--verify", "--quiet", "HEAD"],
                      stdout=subprocess.DEVNULL).returncode:
        subprocess.run(git + ["sparse-checkout", "set", "--no-cone",
                              *("/" + path for path in SOURCE_PATHS)], check=True)
        subprocess.run(git + ["fetch", "--depth=1", "--filter=blob:none",
                              "origin", REVISIONS[stage]], check=True)
        subprocess.run(git + ["checkout", "-q", "--detach", REVISIONS[stage]], check=True)
    print("Verified", stage, source(work, stage), REVISIONS[stage], flush=True)


def index_mars(work, archive):
    """Keep JPEGs in the original TAR. Save byte ranges in the study's manifest order."""
    print("Checking the MARS archive and indexing JPEGs. This can take several minutes.", flush=True)
    if digest(archive, md5) != MARS_MD5:
        raise ValueError("Expected the original uncompressed mars_multi_camera_boll.tar")
    with (HERE / "splits/mars.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(int(row["clip"]), int(row["frame"])): {} for row in csv.DictReader(stream)}
    with tarfile.open(archive, "r:") as tar:
        for item in tar:
            tar.members.clear()
            match = MEMBER.fullmatch(Path(item.name).name)
            if match and item.isfile():
                clip, camera, frame = map(int, match.groups())
                if (clip, frame) in rows:
                    group = rows[clip, frame]
                    if camera in group:
                        raise ValueError(f"Duplicate MARS image {item.name}")
                    group[camera] = (item.offset_data, item.size)
    dest = work / "mars.jsonl"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for (clip, frame), group in rows.items():
            if len(group) != 3:
                raise ValueError(f"Incomplete MARS timestamp {clip}, {frame}")
            record = dict(clip=clip, frame=frame, byte_ranges=[group[i] for i in (2, 0, 1)])
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    if digest(tmp) != INDEX_HASH:
        raise ValueError("Archive positions differ from the pretraining manifest")
    tmp.replace(dest)
    stat = archive.stat()
    write_json(work / "archive.json", dict(path=str(archive), size=stat.st_size,
                                           mtime_ns=stat.st_mtime_ns, md5=MARS_MD5))
    print(f"Verified {len(rows):,} synchronized timestamps.")


def prepare_tan(work, tan):
    check_data(tan)
    data = work / "data"
    for directory in ("images", "labels"):
        (data / directory).mkdir(exist_ok=True, parents=True)
    for role in ("train.txt", "val.txt"):
        manifest = HERE / "splits" / role
        for name in manifest.read_text("utf-8").splitlines():
            for item in (Path(name), Path("labels") / (Path(name).stem + ".txt")):
                if (tan / item).resolve() != (data / item).resolve():
                    shutil.copyfile(tan / item, data / item)
        shutil.copyfile(manifest, data / role)
    print("Verified detector dataset", field_data(work))


def main():
    parser = cli(__doc__, experiment=False)
    parser.add_argument("--mars", type=Path, help="Path to the original MARS TAR")
    parser.add_argument("--tan", type=Path, help="Extracted image_dataset directory")
    args = parser.parse_args()
    if not args.mars and not args.tan:
        parser.error("Supply --mars, --tan, or both.")
    work = args.work.resolve()
    check_data(None)
    if args.tan:
        fetch(work, "detector")
        prepare_tan(work, args.tan.resolve())
    if args.mars:
        fetch(work, "ssl")
        index_mars(work, args.mars.resolve())


if __name__ == "__main__":
    main()
