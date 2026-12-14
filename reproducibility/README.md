# Reproducing the cotton boll detection comparison

This guide covers the four experiments in [Table 1](../README.md#results-and-discussion). You can [verify the table from saved scores](#verify-table-1-from-the-saved-records) with Python alone or train each model from scratch using the original data splits. The repository includes code, image lists, and metrics. Training produces the model weights locally.

## 1. Set up the environment

Run all commands from the repository root. Use Git and a fresh Python 3.10 environment. Full training uses one NVIDIA GPU. The original runs used an RTX 5080 with the CUDA 12.8 builds of PyTorch 2.7.1 and torchvision 0.22.1.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a Linux shell. Install the PyTorch wheels first, followed by the remaining [requirements](requirements.txt).

```sh
python -m pip install --no-deps torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reproducibility/requirements.txt
python -m pip check
```

For CPU checks and evaluation, replace `cu128` with `cpu` in the first command. The setup script downloads the two pinned revisions of [Petti et al.’s code](https://github.com/UGA-BSAIL/self-supervised-learning). Each training stage loads the Ultralytics fork from its own revision.

## 2. Prepare the data

- Download `mars_multi_camera_boll.tar` from the [MARS Multi-Camera Cotton Boll Dataset](https://zenodo.org/records/18164649). Leave the TAR intact. The pretraining loader reads the JPEGs directly from the archive.
- Download `image_dataset.zip` from [Tan’s cotton boll dataset](https://doi.org/10.6084/m9.figshare.28635905.v1). Extract it and locate the `image_dataset` folder containing `images/` and `labels/`. Keep the original filenames and leading zeros.

Substitute your paths in the following command. [prepare.py](prepare.py) verifies the source files, indexes the synchronized MARS views, and copies only the selected detector images and labels. The first run needs internet access to fetch the source revisions using Git.

```sh
python reproducibility/prepare.py --mars "/data/mars_multi_camera_boll.tar" --tan "/data/image_dataset"
```

Scripts use `reproducibility/work/` by default. To store data and checkpoints on another drive, pass the same `--work "/path/to/work"` to each command, including setup. Keep the original TAR at its indexed location. If you move it, rerun setup with `--mars`.

### Image selections

Each row in [mars.csv](splits/mars.csv) identifies one timestamp by clip and frame number. The 85,717 timestamps yield 257,151 images. Paper cameras **2, 3, 5** correspond to archive cameras **2, 0, 1**, respectively. The encoder receives the views in archive order 0, 1, 2.

| Detector split | Multi-plant | Single-plant | Total |
| --- | ---: | ---: | ---: |
| [Training](splits/train.txt) | 70 | 46 | 116 |
| [Validation](splits/val.txt) | 105 | 69 | 174 |

## 3. Run the experiments

First check the data and model setup on CPU. This command verifies the camera and timestamp order for all 40 epochs against the [saved batch records](results/pretraining.csv) and runs each model on four real triplets. It performs no optimizer updates.

```sh
python reproducibility/run_all.py --check
```

### Run all four in sequence

```sh
python reproducibility/run_all.py
```

For each experiment, [run_all.py](run_all.py) runs 40 epochs of [self-supervised pretraining](pretrain.py), 100 epochs of [detector training](train_detector.py), and a separate [FP32 evaluation](evaluate.py) of the selected `best.pt`. The four experiments share the same labeled images and initialization. Each pretraining run starts from seed 42.

| Experiment ID | Contrastive input | Reconstruction input |
| --- | --- | --- |
| `simclr` | Three original views | None |
| `separate50` | Three original views | A separate copy of one view with 50% masked |
| `shared30` | Two original views and one masked view | The same view with 30% masked |
| `shared50` | Two original views and one masked view | The same view with 50% masked |

### Run a single experiment

Replace `shared50` with any ID from the table. The commands below run the same stages individually.

```sh
python reproducibility/pretrain.py --experiment shared50
python reproducibility/train_detector.py --experiment shared50
python reproducibility/evaluate.py --experiment shared50
```

After pretraining, `python reproducibility/train_detector.py --experiment shared50 --check` verifies the transferred weights, frozen layers, both image loaders, and a CPU forward pass. To evaluate the trained detector on CPU, append `--device cpu` to the evaluation command.

### Continue an interrupted run

Pretraining saves the model, optimizer, mixed-precision scaler, and random generator states after each complete epoch. Use `python reproducibility/run_all.py --resume` to reuse completed stages and resume interrupted pretraining. For a single run, use `python reproducibility/pretrain.py --experiment shared50 --resume`. If the detector fit was interrupted, move its incomplete `detector/` directory aside before restarting that stage. The detector restarts from the saved epoch-40 backbone.

The pretraining loader uses eight workers. If host memory is limited, add `--workers 0` to `run_all.py` or `pretrain.py`. This leaves the timestamp batches and BatchNorm groups unchanged.

## 4. Compare the results

Each experiment writes its files to `work/runs/<experiment>/` under the reproducibility directory.

| File | Contents |
| --- | --- |
| `pretraining.pt`, `pretraining.json` | Latest complete pretraining checkpoint and epoch history |
| `backbone.pt` | Weights transferred from epoch 40 |
| `epochs.json`, `selection.json` | Detector validation history, selected epoch, and checkpoint checksum |
| `detector/weights/best.pt` | Selected detector |
| `validation.json` | FP32 precision, recall, AP50, and AP50–95 on 174 images |

The full run writes `work/comparison.csv`. It reports metrics as fractions, each AP50 gain over the new SimCLR run in percentage points, and the difference from the corresponding archived AP50. You can regenerate the comparison from completed runs without training again.

```sh
python reproducibility/run_all.py --compare-only
```

**The same 174 validation images determine the best epoch and the reported scores.** There is no independent test set in this comparison. The archived GPU runs reached 67.13% AP50 for SimCLR and 68.90% for the shared 50% hybrid, a gain of 1.77 percentage points. Results can vary across devices. When we re-evaluated the four original checkpoints on CPU, the largest absolute AP50 difference from the GPU evaluations was 0.023 percentage points.

## Verify Table 1 from the saved records

This command requires only Python 3.10 or later. It needs no GPU, package installation, or images.

```sh
python reproducibility/check_results.py
```

The [verification script](check_results.py) checks the image lists, derives the selected epochs from the [validation histories](results/epochs.csv), and recalculates Table 1 from the [unrounded FP32 scores](results/best.csv). It uses the archived records independently of any new runs. To check the original image and label contents too, add `--tan "/data/image_dataset"`.

## Implementation details

We used revisions [5b864af](https://github.com/UGA-BSAIL/self-supervised-learning/tree/5b864af84a9fedd81d009018c6ac986438eac07e) for pretraining and [b74faa2](https://github.com/UGA-BSAIL/self-supervised-learning/tree/b74faa2a43f23f3ebc0b359cae0019bf3c8260e0) for detection. The complete commit IDs are pinned in [common.py](common.py).

### Pretraining

The [MARS loader](mars.py) shuffles the 85,717 timestamps each epoch and uses 1,071 full batches of 80 timestamps, leaving out the last 37. Each batch contains 240 images resized to 410 × 410 pixels. The encoder processes each camera in two BatchNorm groups of 40 images. The contrastive loss uses all 240 projections together, giving each image two positive views and 237 negatives. We used AdamW with a learning rate of 0.001, a 256-dimensional projection, and a temperature of 0.10.

For the [hybrid objective](hybrid.py), we cycled through archive cameras 2, 0, and 1, masking one camera per batch. Each image contained 100 patches of 41 × 41 pixels. We randomly hid 30 or 50 distinct patches using a seed of 43 plus the zero-based global batch number. We filled hidden pixels with 0.5 on a 0–1 scale. Only clean images updated the running BatchNorm statistics.

The hybrid loss was `SimCLR loss + 0.10 × reconstruction loss`. The decoder predicted RGB values from spatial features of the masked view. We averaged the squared error over hidden RGB values only. Both losses contributed to one optimizer step per batch.

### Detection and checkpoint selection

We transferred the first 10 YOLOv8l modules from the epoch-40 encoder. Each of its two BatchNorm groups supplied two detector slots. We froze backbone weights while allowing the running statistics to update. The detector used AdamW, seed 42, 640-pixel inputs, and batches of eight for training and validation.

The trainer saved the last epoch with the highest validation fitness, calculated as `0.10 × AP50 + 0.90 × AP50–95` and rounded to five decimal places. Final evaluation used FP32, a confidence threshold of 0.001, a non-maximum suppression IoU threshold of 0.70, and at most 300 detections per image.
