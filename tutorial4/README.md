# Tutorial 4 — JPEG-Style DCT Pipeline with Watermark Embedding

## Overview

A JPEG-like compression pipeline built from scratch — colour conversion, 8×8 block DCT, standard quantization tables, zigzag scanning — extended with a first watermark: one bit per block embedded by adjusting the parity of the last non-zero AC coefficient. This tutorial establishes the quantized-DCT-domain embedding technique that Tutorial 5 later attacks.

## Learning Objectives

- Implement the core JPEG stages: RGB→YCbCr, 8×8 block DCT, luminance/chrominance quantization tables, zigzag ordering.
- Embed a binary logo into quantized DCT coefficients via coefficient parity.
- Understand why the last non-zero AC coefficient is chosen over the DC coefficient.
- Measure the distortion cost of compression vs compression-plus-watermarking (MSE, ABE).

## Concepts Covered

JPEG quantizes 8×8 DCT blocks with a table that discards perceptually less important coefficients. The DC coefficient holds a block's average brightness — modifying it visibly shifts the whole block — while AC coefficients hold detail, so small changes there are less noticeable. Storing a bit in a coefficient's parity (even = 0, odd = 1) hides data inside the compressed representation itself.

## Practical Work

- **Input:** cover `Baboon.tiff` (512×512 RGB); watermark `FAIX.png` binarised to 64×64 (threshold 85, one bit per 8×8 block).
- **Processing:** RGB→YCbCr; per-block 2D DCT on the Y channel; quantization with the standard JPEG luminance table (QY); zigzag scan to locate each block's last non-zero AC coefficient; parity forced to match the watermark bit; inverse pipeline back to RGB.
- **Output:** JPEG-like reconstructed image, watermarked image, and MSE/ABE comparisons.
- **Tools:** Python, NumPy, SciPy, Pillow.

## Method / Workflow

```text
RGB Cover → YCbCr → 8×8 blocks → DCT → Quantize (QY)
    ↓
Zigzag scan → last non-zero AC coefficient → force parity = watermark bit
    ↓
Dequantize → Inverse DCT → Watermarked image
    ↓
MSE / ABE vs original
```

## Results / Observations

- MSE after JPEG-like reconstruction alone: **2578.1776**; after adding the watermark: **2580.8050** — the embedding cost is marginal compared to the quantization loss itself.
- Documented analysis (submission questions): the DC coefficient is avoided because changing it alters block brightness visibly; stronger quantization zeroes or changes more AC coefficients, which can destroy the parity-stored bits and reduce extraction accuracy; MSE rises after embedding because coefficient changes propagate to reconstructed pixels.

## Evidence

```markdown
![Cover, JPEG-like reconstruction, and watermarked image](images/pipeline-comparison.png)
```

## Skills Practiced

JPEG compression internals (YCbCr, block DCT, quantization tables, zigzag) · quantized-domain watermark embedding · coefficient-parity encoding · Python (NumPy, SciPy, Pillow) · distortion measurement (MSE, ABE)

## Key Takeaways

Embedding inside the quantized JPEG domain places the watermark in the same representation the compressor uses — a design whose robustness consequences (strong against matching JPEG, fragile against re-quantization) are tested experimentally in Tutorial 5.
