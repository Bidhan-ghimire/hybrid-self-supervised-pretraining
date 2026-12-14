"""Three-view NT-Xent with optional masked RGB reconstruction."""

from contextlib import contextmanager, ExitStack, nullcontext
from functools import partial
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from common import EXPERIMENTS

CAMERA_CYCLE = (2, 0, 1)  # archive IDs for paper cameras 2, 3, 5
WEIGHT = 0.10


class RGBDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(2048, 64, 1), nn.SiLU(),
                                    nn.Conv2d(64, 3 * 8 * 8, 3, padding=1), nn.PixelShuffle(8))

    def forward(self, features, size):
        output = F.interpolate(self.layers(features), size=size, mode="bilinear", align_corners=False)
        return output.sigmoid()


def make_mask(images, count, step):
    """Choose count distinct cells per image from a 10 by 10 grid."""
    generator = torch.Generator(device=images.device).manual_seed(43 + step)
    ranks = torch.rand((len(images), 100), device=images.device, generator=generator).argsort(1)
    mask = torch.zeros_like(ranks, dtype=torch.bool).scatter_(1, ranks[:, :count], True)
    h, w = images.shape[-2:]
    if h % 10 or w % 10:
        raise ValueError("Images must divide evenly into the 10 by 10 patch grid")
    return mask.view(-1, 1, 10, 10).repeat_interleave(h // 10, 2).repeat_interleave(w // 10, 3)


def select_bn40(encoder):
    """Keep initialized slices 0 and 2. Each will see half of each 80-image camera batch."""
    sites = [layer for layer in encoder.modules() if hasattr(layer, "_slice_norm_layers")]
    if not sites:
        raise ValueError("Expected Petti's sliced BatchNorm implementation")
    for site in sites:
        if site._num_slices != 4:
            raise ValueError("Expected four initial BatchNorm slices")
        first, second = site._slice_norm_layers[::2]
        for i in (1, 2, 3):
            delattr(site, f"slice_norm_{i}")
        site.add_module("slice_norm_1", second)
        site._slice_norm_layers = [first, second]
        site._num_slices = 2
    return [tuple((site, site._slice_norm_layers[i]) for site in sites) for i in (0, 1)]


@contextmanager
def temporary_statistics(layers):
    """Use current minibatch statistics without committing a masked or replayed update."""
    saved = []
    try:
        for layer in layers:
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(layer, key)
                saved.append((layer, key, value))
                setattr(layer, key, value.clone())
        yield
    finally:
        for layer, key, value in saved:
            setattr(layer, key, value)


def encode(ssl, route, images, *, pool=False):
    with ExitStack() as stack:
        for site, norm in route:
            stack.enter_context(patch.object(site, "forward", norm.__call__))
        device = images.device.type
        stack.enter_context(torch.autocast(device, dtype=torch.get_autocast_dtype(device),
                                           enabled=torch.is_autocast_enabled(device), cache_enabled=False))
        features = ssl.encoder(images)
        return ssl.projection.average_pool(features) if pool else features


def streamed(fn, route, *inputs, masked=False, retain=False):
    """Recompute activations during backward while preserving the clean BN state."""
    norms = [layer for _, layer in route]

    def contexts():
        return (temporary_statistics(norms) if masked else nullcontext(),
                temporary_statistics(norms))

    if retain:
        with temporary_statistics(norms) if masked else nullcontext():
            return fn(*inputs)
    return checkpoint(fn, *inputs, use_reentrant=False, preserve_rng_state=True, context_fn=contexts)


def rgb_error(decoder, features, target, mask):
    prediction = decoder(features, target.shape[-2:]).float()
    return ((prediction - target).square() * mask).sum()


def separate_reconstruction(model, routes, target, mask, denominator):
    """Encode the extra masked copy after the contrastive backward frees its graph."""
    def region(image, original, hidden, *, route):
        features = encode(model["ssl"], route, image)
        return rgb_error(model["decoder"], features, original, hidden) / denominator

    terms = []
    for route, original, hidden in zip(routes, target.chunk(2), mask.chunk(2), strict=True):
        image = original.masked_fill(hidden, 0.5)
        terms.append(streamed(partial(region, route=route), route, image, original, hidden, masked=True))
    return sum(terms)


def projections(model, routes, views, masked_camera=None, mask=None):
    """Return three projection batches and the shared view's summed reconstruction error."""
    ssl = model["ssl"]
    outputs, errors = [], []
    shared = masked_camera is not None
    for camera, original in enumerate(views):
        masked = camera == masked_camera
        if masked:
            # Preserve the same three clean updates per BN layer as the control.
            with torch.no_grad():
                clean = [encode(ssl, route, x, pool=True)
                         for route, x in zip(routes, original.chunk(2), strict=True)]
                ssl.projection(torch.cat(clean))
        image = original.masked_fill(mask, 0.5) if masked else original
        pooled = []
        for i, (route, chunk) in enumerate(zip(routes, image.chunk(2), strict=True)):
            fn = partial(encode, ssl, route, pool=not shared)
            features = streamed(fn, route, chunk, masked=masked,
                                retain=not shared and (camera, i) == (2, 1))
            pooled.append(ssl.projection.average_pool(features) if shared else features)
            if masked:
                errors.append(rgb_error(model["decoder"], features, original.chunk(2)[i], mask.chunk(2)[i]))
        with temporary_statistics([ssl.projection.bn]) if masked else nullcontext():
            outputs.append(ssl.projection(torch.cat(pooled)))
    return outputs, sum(errors)


def backward(model, routes, criterion, views, experiment, step, scaler):
    """Accumulate both gradients for exactly one optimizer step per timestamp batch."""
    camera = CAMERA_CYCLE[step % 3]
    target = views[camera]
    count = EXPERIMENTS[experiment]
    shared = experiment.startswith("shared")
    mask = make_mask(target, count, step) if count else None
    hidden_values = target.numel() * count // 100
    device = target.device.type

    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda", cache_enabled=not shared):
        features, squared_error = projections(model, routes, views, camera if shared else None, mask)
        contrast = criterion(*features)
    if shared:
        mse = squared_error / hidden_values
        scaler.scale(contrast + WEIGHT * mse).backward()
    else:
        scaler.scale(contrast).backward()
        mse = contrast.new_zeros(())
        if count:
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda", cache_enabled=False):
                mse = separate_reconstruction(model, routes, target, mask, hidden_values)
            scaler.scale(WEIGHT * mse).backward()
    return contrast.detach(), mse.detach(), mask
