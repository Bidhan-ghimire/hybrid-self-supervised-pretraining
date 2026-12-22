# Beyond Contrastive Learning: Hybrid Self-Supervised Pretraining for Cotton Boll Detection

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/hybrid-self-supervised-pretraining/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/hybrid-self-supervised-pretraining)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/hybrid-self-supervised-pretraining/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/hybrid-self-supervised-pretraining)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/hybrid-self-supervised-pretraining/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/hybrid-self-supervised-pretraining)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/hybrid-self-supervised-pretraining/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968586223 "Add a public thumbs-up reaction to this project's comment")

![The model matches a half-masked image from camera 3 to views from cameras 2 and 5 and reconstructs the hidden patches. YOLOv8l uses the pretrained backbone to detect cotton bolls.](figures/figure-1-hybrid-workflow.png)

*Figure 1. With half of the camera 3 image masked, the model learns to match it to the views from cameras 2 and 5 and reconstruct the hidden patches. We then transfer the pretrained backbone to YOLOv8l to detect cotton bolls.*

One challenge in agricultural robotics is developing computer vision models that learn effectively from limited labeled data. In applications such as automated plant phenotyping, field robots can collect images much faster than researchers can label them. Self-supervised learning (SSL) helps address this gap by allowing models to learn visual features from unlabeled images. Our hybrid approach combines contrastive and non-contrastive learning during pretraining. The contrastive task teaches the model to match different views of the same plant, while the non-contrastive task teaches it to reconstruct masked regions of an image. Using the same labeled images for detector training, we tested whether this hybrid approach improved cotton boll detection over contrastive learning alone.

## Materials and Methods

We used the [MARS Multi-Camera Cotton Boll Dataset](https://zenodo.org/records/18164649) released by [Petti et al. (2026)](https://doi.org/10.1016/j.plaphe.2026.100193) for self-supervised pretraining and [Tan’s cotton boll dataset (2025)](https://doi.org/10.6084/m9.figshare.28635905.v1) for detector training and validation. We selected cameras 2, 3, and 5 from MARS, following the numbering used by Petti et al. Together, they provided three synchronized views at each of 85,717 timestamps, yielding 257,151 unlabeled images. To evaluate the pretrained backbones with limited labeled data, we selected 290 annotated images from Tan’s dataset. We divided these images into **116 training images** (70 multi-plant and 46 single-plant) and **174 validation images** (105 multi-plant and 69 single-plant). Both sets retained approximately the same proportions of multi-plant and single-plant images as Tan’s full dataset. The training set contained 7,287 bounding boxes, about 63 per image. To avoid including nearly identical images in both sets, we sampled different segments of each field recording, keeping training and validation images at least 1,000 frames apart. We used this fixed split to compare all pretraining methods on the same labeled images.

To test whether masked image reconstruction improved cotton boll detection, we compared three hybrid models with a baseline we pretrained using contrastive learning alone. We adapted the [training code released by Petti et al.](https://github.com/UGA-BSAIL/self-supervised-learning) for all four models. Each used SimCLR ([Chen et al., 2020](https://proceedings.mlr.press/v119/chen20j.html)) to match synchronized views and distinguish them from images captured at other times. For the hybrid models, we added a decoder to reconstruct randomly masked patches of 41 × 41 pixels in each 410 × 410 image. We masked one camera view per batch, cycling through the three cameras. [Figure 2](figures/figure-2-separate-and-shared-views.png) compares the separate and shared masked views at 50% masking. A third hybrid experiment used the shared view with 30% masking. The hybrid loss combined the SimCLR loss with 0.10 times the mean squared error over the hidden RGB values. We pretrained all four models for 40 epochs using seed 42, identical batches of 80 timestamps, and BatchNorm groups of 40 images. We transferred each pretrained backbone to YOLOv8l, froze its weights, and trained the detector for 100 epochs with 640-pixel inputs and a batch size of eight.

![Separate and shared masked views. In A, SimCLR compares three original views and the decoder uses a masked copy of camera 3. In B, SimCLR and the decoder both use features from the masked camera 3 image. Both losses update the same encoder.](figures/figure-2-separate-and-shared-views.png)

*Figure 2. With 50% masking, the masked view contributes to reconstruction alone (A) or to both tasks (B).*

## Results and Discussion

**Table 1. Cotton boll detection on 174 validation images.** We selected each detector’s best checkpoint (`best.pt`) by validation fitness and evaluated it in full precision on the same images.

| Pretraining method | Area masked | Precision | Recall | AP50 | AP50 gain (percentage points) | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contrastive learning only (SimCLR) | 0% | 72.65% | 59.30% | 67.13% | — | 29.75% |
| Hybrid, separate masked view | 50% | **73.33%** | 60.71% | 68.56% | +1.43 | **31.41%** |
| Hybrid, shared masked view | 30% | 69.99% | 60.87% | 67.75% | +0.62 | 30.52% |
| Hybrid, shared masked view | 50% | 71.69% | **62.28%** | **68.90%** | **+1.77** | 30.90% |

All three hybrid models achieved higher AP50 and AP50–95 than the contrastive-only baseline using the same 116 labeled training images. At 50% masking, the separate-view model raised AP50 from 67.13% to 68.56% even though SimCLR still compared three unmasked views. This gain suggests that learning to reconstruct hidden patches helped the backbone extract features useful for boll detection. Sharing the masked view between tasks raised AP50 by a further 0.34 percentage points to **68.90%**. Compared with the separate-view model, the shared-view model missed fewer bolls, but a larger share of its predictions were false positives. These errors affect boll counts in opposite directions, so we would need to compare predicted and annotated counts per image to determine which model counts bolls more accurately.

## Conclusion

Our findings suggest that combining multi-view contrastive learning with masked image reconstruction can help computer vision models learn more effectively from limited labeled data. The improved cotton boll detection performance compared with contrastive learning alone highlights the potential of hybrid self-supervised learning for automated plant phenotyping, particularly in applications where manual annotation is labor-intensive and costly. Future research should investigate whether hybrid pretraining can achieve comparable detection accuracy with fewer labeled images and whether these benefits extend to other crops and phenotyping tasks.

## Reproducibility

The [reproducibility guide](reproducibility/README.md) includes the image splits, code, and instructions for pretraining all four models, training the cotton boll detectors, and comparing their validation results with Table 1.
