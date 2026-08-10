from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn
from skimage.metrics import structural_similarity as ssim


# -----------------------------------------------------------
# STEP 0: GET THE FOLDER OF THIS PYTHON SCRIPT
# -----------------------------------------------------------
# The program will look for the required images in the same folder
# as this Python file, not the folder where Python was started.
def get_base_dir():
    return Path(__file__).resolve().parent


# -----------------------------------------------------------
# STEP 1: JPEG LUMINANCE QUANTIZATION TABLE
# -----------------------------------------------------------
# QY is the standard JPEG-like quantization table for the Y channel.
# In this tutorial, watermark bits are embedded only in the Y channel.
QY = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)


# -----------------------------------------------------------
# STEP 2: CREATE ZIGZAG ORDER
# -----------------------------------------------------------
# JPEG reads 8x8 DCT coefficients in zigzag order.
# Low-frequency coefficients appear first and high-frequency coefficients later.
ZZ = []
for s in range(15):
    if s % 2 == 0:
        r = min(s, 7)
        c = s - r
        while r >= 0 and c < 8:
            ZZ.append((r, c))
            r -= 1
            c += 1
    else:
        c = min(s, 7)
        r = s - c
        while c >= 0 and r < 8:
            ZZ.append((r, c))
            r += 1
            c -= 1


# -----------------------------------------------------------
# STEP 3: SET FALLBACK COEFFICIENT POSITION
# -----------------------------------------------------------
# If an 8x8 block has no non-zero AC coefficient, this position
# is used as a backup embedding position.
FALLBACK_POS = 10


# -----------------------------------------------------------
# STEP 4: LOAD IMAGES
# -----------------------------------------------------------
# Load the cover image in RGB format.
# Load the logo in grayscale, resize it, and convert it into binary bits.
def load_rgb_image(path, size=(512, 512)):
    image = Image.open(path).convert("RGB").resize(size)
    return np.array(image, dtype=np.uint8)


def load_binary_logo(path, size=(64, 64), threshold=85):   #threshold nak bagi balck and wite not too aggresive in faix logo
    image = Image.open(path).convert("L")  #L = grayscale
    image = image.resize(size, Image.Resampling.NEAREST)
    gray = np.array(image, dtype=np.uint8)
    bits = (gray > threshold).astype(np.uint8)
    return gray, bits


# -----------------------------------------------------------
# STEP 5: RGB <-> YCbCr CONVERSION
# -----------------------------------------------------------
# Convert RGB to YCbCr so that watermarking can focus on the Y channel.
# Convert YCbCr back to RGB after reconstruction.
def rgb_to_ycbcr(rgb):
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b  #green the most color stored brightness
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0 #crominance blue store blue the most
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0 #crominance red store red the most
    return np.stack([y, cb, cr], axis=2)


def ycbcr_to_rgb(ycbcr):
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack([r, g, b], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


# -----------------------------------------------------------
# STEP 6: 2D DCT AND INVERSE 2D DCT
# -----------------------------------------------------------
# DCT converts each 8x8 block into frequency coefficients.
# Inverse DCT reconstructs the block back into image form.
def dct2(block):
    return dctn(block.astype(np.float64), type=2, norm="ortho")


def idct2(block):  #inverse dct
    return idctn(block.astype(np.float64), type=2, norm="ortho")


# -----------------------------------------------------------
# STEP 7: ZIGZAG AND INVERSE ZIGZAG HELPERS
# -----------------------------------------------------------
# Convert an 8x8 block into a 1D zigzag vector.
# Convert the 1D zigzag vector back into an 8x8 block.
def zigzag(block):
    return np.array([block[r, c] for r, c in ZZ], dtype=np.int32)


def inverse_zigzag(vec):
    block = np.zeros((8, 8), dtype=np.int32)
    for value, (r, c) in zip(vec, ZZ):
        block[r, c] = int(value)
    return block


# -----------------------------------------------------------
# STEP 8: QUANTIZE Y CHANNEL BLOCKS
# -----------------------------------------------------------
# Split the Y channel into 8x8 blocks.
# Apply DCT and quantization to each block.
def quantize_y_blocks(y_channel):
    h, w = y_channel.shape
    qblocks = np.zeros((h // 8, w // 8, 8, 8), dtype=np.int32)
    for by in range(h // 8):
        for bx in range(w // 8):
            block = y_channel[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8]
            coeff = dct2(block - 128.0)
            qblocks[by, bx] = np.round(coeff / QY).astype(np.int32)
    return qblocks


# -----------------------------------------------------------
# STEP 9: RECONSTRUCT Y CHANNEL FROM QUANTIZED BLOCKS
# -----------------------------------------------------------
# Dequantize each block and use inverse DCT to rebuild the Y channel.
def reconstruct_y(qblocks):
    h, w = qblocks.shape[0] * 8, qblocks.shape[1] * 8
    y = np.zeros((h, w), dtype=np.float64)
    for by in range(qblocks.shape[0]):
        for bx in range(qblocks.shape[1]):
            dequant = qblocks[by, bx].astype(np.float64) * QY
            block = idct2(dequant) + 128.0
            y[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8] = block
    return y


# -----------------------------------------------------------
# STEP 10: FORCE COEFFICIENT PARITY TO MATCH WATERMARK BIT
# -----------------------------------------------------------
# If the coefficient parity does not match the watermark bit,
# adjust the coefficient by 1.
def set_parity(value, bit):
    value = int(value)
    if value == 0:
        value = 1
    if abs(value) % 2 != int(bit):
        value = value + 1 if value > 0 else value - 1
    if value == 0:
        value = 1 if bit else 2
    return value


# -----------------------------------------------------------
# STEP 11: EMBED LOGO BITS INTO Y CHANNEL BLOCKS
# -----------------------------------------------------------
# For each logo bit, find the last non-zero AC coefficient.
# Then adjust its parity to store either bit 0 or bit 1.
def embed_logo(qblocks_y, logo_bits):
    wm = qblocks_y.copy()
    key_positions = []
    bits = logo_bits.flatten()
    blocks_x = wm.shape[1]
    for idx, bit in enumerate(bits):
        by, bx = divmod(idx, blocks_x)
        vec = zigzag(wm[by, bx])
        pos = FALLBACK_POS
        for p in range(63, 0, -1):
            if vec[p] != 0:
                pos = p
                break
        vec[pos] = set_parity(vec[pos], bit)
        wm[by, bx] = inverse_zigzag(vec)
        key_positions.append(pos)
    return wm, key_positions


# -----------------------------------------------------------
# STEP 12: EXTRACT LOGO BITS FROM Y CHANNEL BLOCKS
# -----------------------------------------------------------
# Use the saved key positions to read the parity of each coefficient.
# The parity values become the extracted watermark bits.
def extract_logo(qblocks_y, key_positions, shape=(64, 64)):
    bits = []
    blocks_x = qblocks_y.shape[1]
    total = shape[0] * shape[1]
    for idx in range(total):
        by, bx = divmod(idx, blocks_x)
        vec = zigzag(qblocks_y[by, bx])
        bits.append(abs(int(vec[key_positions[idx]])) % 2)
    return np.array(bits, dtype=np.uint8).reshape(shape)


# -----------------------------------------------------------
# STEP 13: BUILD RGB IMAGE USING THE MODIFIED Y CHANNEL
# -----------------------------------------------------------
# Replace only the Y channel with the reconstructed watermarked Y channel.
# Keep the original Cb and Cr channels from the cover image.
def build_rgb_from_y(original_rgb, qblocks_y):
    ycbcr = rgb_to_ycbcr(original_rgb)
    ycbcr[..., 0] = reconstruct_y(qblocks_y)
    return ycbcr_to_rgb(ycbcr)


# -----------------------------------------------------------
# STEP 14: IMAGE QUALITY METRICS
# -----------------------------------------------------------
# MSE, PSNR, and SSIM measure visual distortion between images.
def mse(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(a, b):
    value = mse(a, b)
    if value == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / value))


def ssim_rgb(a, b):
    return float(ssim(a, b, channel_axis=2, data_range=255))


# -----------------------------------------------------------
# STEP 15: WATERMARK ROBUSTNESS METRICS
# -----------------------------------------------------------
# BER measures bit errors between original and extracted logo.
# NC measures similarity between original and extracted logo.
def ber(reference_bits, test_bits):
    x = reference_bits.flatten()
    y = test_bits.flatten()
    return float(np.mean(x != y))


def nc(reference_bits, test_bits):
    x = reference_bits.flatten().astype(np.float64)
    y = test_bits.flatten().astype(np.float64)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return 0.0 if denom == 0 else float(np.dot(x, y) / denom)


# -----------------------------------------------------------
# STEP 16: JPEG COMPRESSION ATTACK
# -----------------------------------------------------------
# Save the watermarked image as JPEG in memory.
# This simulates recompression attack without creating a new file.
def jpeg_attack(rgb, quality=50):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    attacked = Image.open(buffer).convert("RGB")
    return np.array(attacked, dtype=np.uint8)


# -----------------------------------------------------------
# STEP 17: NOISE ATTACK FUNCTIONS
# -----------------------------------------------------------
# These functions simulate common image attacks:
# Gaussian noise, Poisson noise, salt-and-pepper noise, and speckle noise.
def gaussian_attack(rgb, sigma=12.0, seed=7): #brightness attack
    rng = np.random.default_rng(seed)
    noisy = rgb.astype(np.float64)
    noisy += rng.normal(0.0, sigma, rgb.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def poisson_attack(rgb, seed=7): #poison adjust multiplication value randomly
    rng = np.random.default_rng(seed)
    values = np.clip(rgb.astype(np.float64), 0, 255)
    noisy = rng.poisson(values).astype(np.float64)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def salt_pepper_attack(rgb, amount=0.02, seed=7): #
    rng = np.random.default_rng(seed)
    noisy = rgb.copy()
    num = int(amount * rgb.shape[0] * rgb.shape[1])
    rows = rng.integers(0, rgb.shape[0], size=num)
    cols = rng.integers(0, rgb.shape[1], size=num)
    half = num // 2
    noisy[rows[:half], cols[:half]] = 0
    noisy[rows[half:], cols[half:]] = 255
    return noisy


def speckle_attack(rgb, sigma=0.08, seed=7):
    rng = np.random.default_rng(seed)
    base = rgb.astype(np.float64)
    noisy = base + base * rng.normal(0.0, sigma, base.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


# -----------------------------------------------------------
# STEP 18: EVALUATE IMAGE AFTER WATERMARKING OR ATTACK
# -----------------------------------------------------------
# Quantize the attacked image, extract the logo, and calculate
# both image-quality and watermark-robustness metrics.
def evaluate_image(name, attacked_rgb, original_rgb, key_positions, logo_bits):
    y = rgb_to_ycbcr(attacked_rgb)[..., 0]
    qblocks = quantize_y_blocks(y)
    extracted = extract_logo(qblocks, key_positions, shape=logo_bits.shape)
    return {
        "attack": name,
        "MSE": mse(original_rgb, attacked_rgb),
        "PSNR": psnr(original_rgb, attacked_rgb),
        "SSIM": ssim_rgb(original_rgb, attacked_rgb),
        "BER": ber(logo_bits, extracted),
        "NC": nc(logo_bits, extracted),
        "extracted": extracted,
    }


# -----------------------------------------------------------
# STEP 19: MAIN PROGRAM
# -----------------------------------------------------------
# Run the full workflow: load images, embed watermark, apply attacks,
# evaluate quality/robustness, and display the results.
def main():
    # Prepare file paths for the cover image and logo image.
    base_dir = get_base_dir()
    cover_path = base_dir / "Baboon.tiff"
    logo_path = base_dir / "FAIX.png"

    # Load the cover image and the binary logo watermark.
    cover_rgb = load_rgb_image(cover_path, size=(512, 512))
    _, logo_bits = load_binary_logo(
        logo_path,
        size=(64, 64),
        threshold=85,
    )

    # Convert the cover image to Y channel and quantize it block by block.
    y_channel = rgb_to_ycbcr(cover_rgb)[..., 0]
    qblocks_y = quantize_y_blocks(y_channel)

    # Embed the logo bits into selected DCT coefficients.
    wm_qblocks_y, key_positions = embed_logo(qblocks_y, logo_bits)
    watermarked_rgb = build_rgb_from_y(cover_rgb, wm_qblocks_y)

    # Evaluate the clean watermarked image before applying attacks.
    clean_result = evaluate_image(
        "Watermarked",
        watermarked_rgb,
        cover_rgb,
        key_positions,
        logo_bits,
    )

    # Apply several attacks and evaluate the extracted watermark after each attack.
    attacked_results = [
        evaluate_image(
            "JPEG",
            jpeg_attack(watermarked_rgb, quality=50),
            cover_rgb,
            key_positions,
            logo_bits,
        ),
        evaluate_image(
            "Gaussian",
            gaussian_attack(watermarked_rgb, sigma=12.0),
            cover_rgb,
            key_positions,
            logo_bits,
        ),
        evaluate_image(
            "Poisson",
            poisson_attack(watermarked_rgb),
            cover_rgb,
            key_positions,
            logo_bits,
        ),
        evaluate_image(
            "Salt & Pepper",
            salt_pepper_attack(watermarked_rgb, amount=0.02),
            cover_rgb,
            key_positions,
            logo_bits,
        ),
        evaluate_image(
            "Speckle",
            speckle_attack(watermarked_rgb, sigma=0.08),
            cover_rgb,
            key_positions,
            logo_bits,
        ),
    ]

    # Print quality and robustness results for the clean watermarked image.
    print("Clean watermarked image")
    print(f"MSE  = {clean_result['MSE']:.4f}")
    print(f"PSNR = {clean_result['PSNR']:.4f}")
    print(f"SSIM = {clean_result['SSIM']:.4f}")
    print(f"BER  = {clean_result['BER']:.4f}")
    print(f"NC   = {clean_result['NC']:.4f}")

    # Print quality and robustness results after attacks.
    print("\nAfter attacks")
    for item in attacked_results:
        line = (
            f"{item['attack']:14s}  "
            f"MSE={item['MSE']:.4f}  "
            f"PSNR={item['PSNR']:.4f}  "
            f"SSIM={item['SSIM']:.4f}  "
            f"BER={item['BER']:.4f}  "
            f"NC={item['NC']:.4f}"
        )
        print(line)

    # Prepare the original logo and JPEG-extracted logo for display.
    original_logo = (logo_bits * 255).astype(np.uint8)
    jpeg_extracted = (attacked_results[0]["extracted"] * 255).astype(np.uint8)

    # Display the cover image, watermarked image, original logo, and extracted logo.
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 2, 1)
    plt.imshow(cover_rgb)
    plt.title("Original Cover")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(watermarked_rgb)
    plt.title("Watermarked Image")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(original_logo, cmap="gray")
    plt.title("Original Binary Logo")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(jpeg_extracted, cmap="gray")
    plt.title("Extracted Logo after JPEG Attack")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------
# STEP 20: RUN THE PROGRAM
# -----------------------------------------------------------
# This makes sure main() runs only when this file is executed directly.
if __name__ == "__main__":
    main()