# Tutorial 3 — DCT Energy Compaction & Progressive Image Reconstruction

## Overview

A hands-on exploration of the Discrete Cosine Transform's energy-compaction property — the foundation of JPEG compression and DCT-domain watermarking. A full-image 2D DCT is applied to a colour image, and the image is progressively reconstructed while keeping only the top-left k×k low-frequency coefficients, showing how much visual information survives at each truncation level.

## Learning Objectives

- Apply the 2D orthonormal DCT and inverse DCT to an image (per RGB channel).
- Understand where image energy concentrates in the DCT coefficient matrix.
- Quantify reconstruction quality with Mean Absolute Error (MAE) as coefficients are discarded.
- Connect energy compaction to why DCT is used for compression and frequency-selective embedding.

## Concepts Covered

The DCT converts spatial pixels into frequency coefficients. Low-frequency coefficients (top-left of the matrix) carry the image's coarse structure and most of its energy; high-frequency coefficients (bottom-right) carry edges and fine texture. Discarding high frequencies blurs the image but preserves its recognisable content — the principle behind lossy compression.

## Practical Work

- **Input:** RGB image (`Lena2.png`), loaded and resized.
- **Processing:** 2D orthonormal DCT (`scipy.fft.dctn`) applied independently to each RGB channel; for each k ∈ {2, 4, 8, 16, 32, 64, 128, 256}, all coefficients outside the top-left k×k region are zeroed and the channel is reconstructed with the inverse DCT (`idctn`), clipped to [0, 255].
- **Output:** a panel of progressive reconstructions, a table of k vs MAE, and an MAE-vs-k graph.
- **Tools:** Python, NumPy, SciPy, Pillow, Matplotlib.

## Method / Workflow

```text
RGB Image
    ↓
2D DCT per channel
    ↓
Keep top-left k×k coefficients (zero the rest)
    ↓
Inverse DCT → reconstructed image
    ↓
MAE vs original, repeated for each k
```

## Results / Observations

- At small k (2–4), reconstructions are very blurry but the overall structure and shapes remain recognisable — high-frequency edge/texture information has been discarded.
- As k increases (32, 64, 128), edges and textures return and MAE decreases steadily.
- As k approaches the full dimension (256 for a 512×512 image), the reconstruction becomes nearly identical to the original with very low MAE.
- Conclusion drawn: DCT concentrates most visually important information in a small subset of low-frequency coefficients, which is why good quality is achievable from few coefficients.

## Evidence

Recommended figures from the tutorial output:

```markdown
![Progressive reconstructions for increasing k](images/progressive-reconstructions.png)
![MAE vs k](images/mae-vs-k.png)
```

## Skills Practiced

DCT / inverse DCT · frequency-domain image analysis · lossy-compression principles · Python (NumPy, SciPy, Pillow, Matplotlib) · quantitative error measurement (MAE)

## Key Takeaways

DCT energy compaction is the reason both JPEG compression and DCT watermarking work: a few low-frequency coefficients determine what an image looks like, leaving mid/high-frequency coefficients as places to compress away — or to hide information.
