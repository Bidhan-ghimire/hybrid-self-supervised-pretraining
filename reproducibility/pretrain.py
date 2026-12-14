"""Pretrain a three-camera SimCLR or hybrid model on the fixed 40-epoch schedule."""

from hashlib import sha256
import json
import math
import os
import random
import time

from common import EXPERIMENTS, REVISIONS, activate, cli, write_json


def initialize(repo, device, experiment):
    import numpy as np
    import torch
    import yaml
    from self_supervised.pipelines.representation_model import RepresentationModel, YoloEncoder
    from self_supervised.pipelines.train_simclr.losses import NtXentLoss
    from hybrid import RGBDecoder, select_bn40

    description = yaml.safe_load((repo / "data/01_raw/yolov8l.yml").read_text(encoding="utf-8"))
    description["scale"] = "l"
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    ssl = RepresentationModel(encoder=YoloEncoder(description), num_outputs=256).to(device)
    sampler_state = torch.get_rng_state().clone()
    model = torch.nn.ModuleDict({"ssl": ssl})
    if EXPERIMENTS[experiment]:
        # The decoder must not advance the shared model's initialization or sampling RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(43)
            model["decoder"] = RGBDecoder().to(device)
    routes = select_bn40(ssl.encoder)
    return model.train(), routes, NtXentLoss(temperature=0.1).to(device), sampler_state


def check_cpu(dataset, model, routes, criterion, plan, experiment):
    """Exercise the real input and heads on a reduced batch, without any optimizer updates."""
    import torch
    from hybrid import make_mask, projections, separate_reconstruction

    count = EXPERIMENTS[experiment]
    shared = experiment.startswith("shared")
    for number, batches, _ in plan:
        if number != 1:
            continue
        sample = [dataset[i] for i in batches[0][:4]]
        views = [torch.stack(images).float() / 255 for images in zip(*sample, strict=True)]
        if len(views) != 3 or any(v.shape != (4, 3, 410, 410) for v in views):
            raise ValueError("Expected four complete RGB triplets")
        with torch.no_grad():
            mask = make_mask(views[2], count, 0) if count else None
            embeddings, error = projections(model, routes, views, 2 if shared else None, mask)
            contrast = criterion(*embeddings)
            mse = 0.0
            if count:
                hidden = int(mask.sum()) * 3
                if hidden != 4 * count * 41 * 41 * 3:
                    raise ValueError("Incorrect masked area")
                mse = error / hidden if shared else separate_reconstruction(model, routes, views[2], mask, hidden)
            if not math.isfinite(float(contrast) + float(mse)):
                raise ValueError("Nonfinite loss")
            print(f"CPU forward passed for {experiment} on four real triplets.")
    print("Verified all 40 epochs of timestamp order and camera IDs. No weights were saved.")


def save(path, obj):
    import torch
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def parameter_hash(module):
    """Match the original run's initialization audit including the lazy projection."""
    import torch
    result = sha256()
    for name, value in module.named_parameters():
        result.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        result.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return result.hexdigest()


def check_initialization(model):
    expected = {"ssl": "2eca4b61b98d6af96a626177ac594a12ad3cd90a36c20657c0b3ac7a1ea27959",
                "decoder": "8f793bea320000d4ad1af5705f6dffb7b0c2e2025e28b1561a866e10e2239186"}
    for name, module in model.items():
        if parameter_hash(module) != expected[name]:
            raise RuntimeError(f"{name} initialization differs from the archived seed-42 GPU run")


def train(args):
    if args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    work = args.work.resolve()
    repo = activate(work, "ssl")
    import torch
    from hybrid import WEIGHT, backward
    from mars import BATCH, STEPS, CameraTriplets, schedule
    from train_detector import backbone

    device = "cpu" if args.check else "cuda"
    if not args.check and not torch.cuda.is_available():
        raise RuntimeError("Full pretraining requires CUDA. Use --check for a CPU input and model check.")
    experiment = args.experiment
    run = work / "runs" / experiment
    dataset = CameraTriplets(work)
    model, routes, criterion, sampler_state = initialize(repo, device, experiment)
    plan = schedule(sampler_state)
    if args.check:
        check_cpu(dataset, model, routes, criterion, plan, experiment)
        return

    run.mkdir(exist_ok=True, parents=True)
    last = run / "pretraining.pt"
    output = run / "backbone.pt"
    config = dict(experiment=experiment, revision=REVISIONS["ssl"], torch=str(torch.__version__),
                  seed=42, batch=BATCH, group=40, epochs=40, patches=EXPERIMENTS[experiment],
                  weight=WEIGHT if EXPERIMENTS[experiment] else 0.0, lr=0.001, temperature=0.1)
    if output.exists() or (last.exists() and not args.resume):
        raise FileExistsError("An earlier run exists. Use --resume for an interrupted run or a fresh --work.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scaler = torch.amp.GradScaler("cuda")
    history = []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Experiment or PyTorch version changed since the saved epoch")
        history = state["history"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    sampler = []
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers,
              persistent_workers=args.workers > 0, pin_memory=True, generator=torch.Generator().manual_seed(42))
    for number, batches, reference in plan:
        if number <= len(history):
            continue
        sampler[:] = batches
        start = time.monotonic()
        mask_digest = sha256()
        updates = []
        total_contrast = total_mse = 0.0
        for i, batch in enumerate(loader):
            step = (number - 1) * STEPS + i
            views = [v.to(device, non_blocking=True).float() / 255 for v in batch]
            if len(views) != 3 or any(v.shape != (BATCH, 3, 410, 410) for v in views):
                raise ValueError("Expected 80 triplets of 410-pixel images")
            optimizer.zero_grad(set_to_none=True)
            contrast, mse, mask = backward(model, routes, criterion, views, experiment, step, scaler)
            if step == 0:
                check_initialization(model)
            if not math.isfinite(float(contrast) + float(mse)):
                raise FloatingPointError(f"Nonfinite loss at global batch {step}")
            previous_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            updates.append(scaler.get_scale() >= previous_scale)
            total_contrast += float(contrast)
            total_mse += float(mse)
            if mask is not None:
                mask_digest.update(mask[:, :, ::41, ::41].contiguous().cpu().numpy().tobytes())
            if (i + 1) % 100 == 0:
                print(f"{experiment} epoch {number}/40 batch {i + 1}/{STEPS}", flush=True)
        if len(updates) != STEPS:
            raise RuntimeError("Incomplete training epoch")
        if config["patches"] and mask_digest.hexdigest() != reference[f"mask{config['patches']}_sha256"]:
            raise RuntimeError(f"Mask sequence differs from the archived GPU run at epoch {number}")
        record = dict(epoch=number, optimizer_steps=sum(updates), contrastive=total_contrast / STEPS,
                      reconstruction=total_mse / STEPS, seconds=time.monotonic() - start,
                      update_schedule_sha256=sha256(bytes(updates)).hexdigest())
        history.append(record)
        save(last, dict(config=config, history=history, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
        write_json(run / "pretraining.json", dict(config=config, history=history))
        print(f"Saved epoch {number}/40. Contrastive {record['contrastive']:.5f}, "
              f"reconstruction {record['reconstruction']:.5f}, updates {sum(updates)}", flush=True)
    if len(history) != 40:
        raise RuntimeError("Incomplete pretraining history")
    lower = backbone(model["ssl"].encoder.yolo.state_dict())
    save(output, dict(experiment=experiment, epoch=40, backbone={k: v.cpu() for k, v in lower.items()}))
    print(output)


if __name__ == "__main__":
    parser = cli(__doc__)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Resume after the last completed epoch")
    mode.add_argument("--check", action="store_true", help="Check all batch orders and a CPU forward pass")
    train(parser.parse_args())
