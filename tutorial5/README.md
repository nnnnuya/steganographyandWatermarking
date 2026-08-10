# Tutorial 5 — DCT Watermark Robustness Under Attacks

## Overview

The JPEG-domain parity watermarking pipeline from Tutorial 4 is extended into a full robustness experiment: the watermarked image is attacked with five image-processing operations, the logo is re-extracted from each attacked image, and both image fidelity (MSE, PSNR, SSIM) and watermark recovery (BER, NC) are measured. This is the first complete embed → attack → extract → evaluate experiment in the course.

## Learning Objectives

- Implement blind-key watermark extraction (re-quantize, read parity at stored key positions).
- Simulate five standard attacks: JPEG recompression, Gaussian, Poisson, salt-and-pepper, and speckle noise.
- Evaluate with both fidelity metrics (MSE/PSNR/SSIM) and recovery metrics (BER/NC).
- Recognise that image quality and watermark survivability are independent properties.

## Concepts Covered

**BER** (bit error rate) counts the fraction of watermark bits extracted incorrectly; **NC** (normalized correlation) scores the similarity of the extracted logo to the original. Fidelity metrics describe how damaged the *image* is; BER/NC describe whether the *watermark* survived — an experiment must report both, since they can disagree.

## Practical Work

- **Input:** cover `Baboon.tiff` (512×512 RGB); watermark `FAIX.png` binarised to 64×64 (threshold 85).
- **Embedding:** identical to Tutorial 4 — parity of the last non-zero AC coefficient per quantized 8×8 Y-channel block, with modified positions saved as an extraction key.
- **Attacks:** JPEG recompression (quality 50, in-memory), Gaussian noise (σ = 12), Poisson noise, salt-and-pepper (2% of pixels), speckle noise (σ = 0.08).
- **Extraction:** re-quantize the attacked image's Y channel and read parity at the keyed positions.
- **Tools:** Python, NumPy, SciPy, Pillow, scikit-image, Matplotlib.

## Method / Workflow

```text
Watermarked image (Tutorial 4 pipeline)
    ↓
Attack (JPEG / Gaussian / Poisson / Salt & Pepper / Speckle)
    ↓
Re-quantize Y channel → read coefficient parity at key positions
    ↓
Extracted 64×64 logo
    ↓
MSE / PSNR / SSIM (image)  +  BER / NC (watermark)
```

## Results / Observations

| Condition | MSE | PSNR (dB) | SSIM | BER | NC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Watermarked, no attack | 169.0105 | 25.8517 | 0.8620 | 0.0000 | 1.0000 |
| JPEG (q=50) | 286.7116 | 23.5564 | 0.7530 | **0.0000** | **1.0000** |
| Gaussian noise | 310.7362 | 23.2069 | 0.7224 | 0.0828 | 0.7375 |
| Poisson noise | 290.4898 | 23.4995 | 0.7352 | 0.0657 | 0.7869 |
| Salt & pepper | 550.1303 | 20.7261 | 0.6811 | **0.2126** | **0.5142** |
| Speckle | 285.9185 | 23.5684 | 0.7416 | 0.0715 | 0.7602 |

- **The watermark survived JPEG recompression perfectly** (BER 0, NC 1.0) — it lives in the same quantized-DCT representation JPEG uses.
- **Salt & pepper was the worst attack on both axes**: worst image quality (PSNR 20.73, SSIM 0.6811) *and* worst extraction (BER 0.2126, NC 0.5142).
- Documented observation: an attacked image can still look acceptable while its watermark degrades badly, because extraction depends on exact coefficient parity — small invisible changes flip bits. This is why BER/NC must accompany PSNR/SSIM.

## Evidence

```markdown
![Cover, watermarked image, original and extracted logo after JPEG attack](images/jpeg-attack-panel.png)
![Terminal metrics for all five attacks](images/attack-metrics.png)
```

## Skills Practiced

Watermark robustness testing · attack simulation (compression + four noise models) · key-based extraction · BER / NC / PSNR / SSIM evaluation · Python (NumPy, SciPy, Pillow, scikit-image) · experimental analysis

## Key Takeaways

Robustness is domain-dependent: a watermark embedded in JPEG's own quantized domain is immune to matching JPEG recompression yet vulnerable to pixel-level corruption — and visual quality metrics alone cannot predict which attacks destroy it.
