# Steganography & Watermarking

Practical exercises, experiments, and a final comparative research project in digital image watermarking and information hiding — all implemented from scratch in Python. The repository documents a learning progression from transform-domain fundamentals through robustness experimentation to an independent DCT-vs-DWT comparative study.

## Learning Journey

```text
DCT fundamentals & energy compaction          (Tutorial 3)
     ↓
JPEG pipeline + first watermark embedding     (Tutorial 4)
     ↓
DCT watermark robustness under attacks        (Tutorial 5)
     ↓
DWT & quantization (JPEG 2000 concepts)       (Tutorial 6)
     ↓
DWT watermarking + robustness testing         (Tutorial 7)
     ↓
Audio psychoacoustics & masking               (Tutorial 8)
     ↓
Final Project: DCT vs DWT comparative study
```

The tutorials build in matched pairs — DCT theory → DCT watermarking → DCT attacks, then DWT theory → DWT watermarking → DWT attacks — before an excursion into audio, culminating in a controlled final experiment that pits the two transform domains against each other with a shared attack suite and automated pipeline.

## Tutorials & Labs

Each tutorial is an individual practical exercise with its own README, code, and evidence — separate from the final project.

| Tutorial | Topic | Main Skills |
| --- | --- | --- |
| [Tutorial 3](tutorials/tutorial-03-dct-progressive-reconstruction/) | DCT energy compaction — progressive k×k reconstruction with MAE analysis | DCT/IDCT, frequency-domain analysis, MAE |
| [Tutorial 4](tutorials/tutorial-04-jpeg-dct-watermark-embedding/) | JPEG-style pipeline (YCbCr, block DCT, quantization, zigzag) with parity watermark embedding | JPEG internals, quantized-domain embedding, MSE/ABE |
| [Tutorial 5](tutorials/tutorial-05-dct-watermark-robustness/) | DCT watermark robustness under 5 attacks (JPEG, Gaussian, Poisson, salt & pepper, speckle) | Attack simulation, BER/NC, PSNR/SSIM, key-based extraction |
| [Tutorial 6](tutorials/tutorial-06-dwt-quantization-jpeg2000/) | DWT + quantization sweep (g = 1…32) — the JPEG 2000 foundation | DWT/IDWT (PyWavelets), quantization, quality-vs-parameter analysis |
| [Tutorial 7](tutorials/tutorial-07-dwt-watermarking-robustness/) | LH₁-subband DWT watermarking under the same 5 attacks | Subband embedding, non-blind extraction, robustness evaluation |
| [Tutorial 8](tutorials/tutorial-08-audio-psychoacoustics/) | Audio psychoacoustics — hearing thresholds, Bark scale, frequency masking | Psychoacoustic modelling, FFT analysis, audio watermarking principles |

Notable experimental findings along the way: the quantized-domain DCT watermark survived JPEG recompression *perfectly* (NC 1.0) while salt-and-pepper noise halved it (Tutorial 5); the DWT detail-band watermark showed the exact inverse — destroyed by visually gentle JPEG (NC 0.34) yet resilient to visually brutal salt-and-pepper (NC 0.87) (Tutorial 7). That inversion — visual quality and watermark survival are independent — is the thread running through the whole repository.

## Final Project

**[Digital Image Watermarking: DCT vs DWT Robustness Comparison](projects/dct-vs-dwt-watermarking/)**

An independent comparative experiment (separate from the tutorial implementations): blind DCT sign-modulation watermarking vs a JPEG2000-inspired Haar-DWT LH-subband method, evaluated under four attacks (JPEG, Gaussian noise, resize, blur) by a fully automated pipeline exporting metrics, graphs, and image grids. Headline result: the DCT baseline outperformed the DWT method on watermark recovery across all four attacks under the tested parameters — with the analysis explaining why the theoretical DWT advantages didn't materialise.

## Tools & Technologies

Python · NumPy · SciPy · OpenCV · PyWavelets · Pillow · scikit-image · Matplotlib

## Skills Demonstrated

- Transform-domain signal processing: DCT, DWT, quantization, zigzag coding, subband analysis
- Digital watermarking: spatial and frequency-domain embedding, blind and non-blind extraction, key management
- Security evaluation: attack simulation (compression, four noise models, geometric, low-pass), robustness testing
- Quantitative analysis: PSNR, SSIM, MSE, ABE, BER, Normalized Correlation; parameter sweeps; honest interpretation of results (including negative findings)
- Engineering: from-scratch implementations, automated experiment pipelines, reproducible CSV/graph outputs
