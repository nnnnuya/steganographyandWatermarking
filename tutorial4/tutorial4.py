from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt 
from scipy.fft import dctn, idctn

#------------------------------------------------------
# STEP 0 : GET THE FOLDER OF THIS PYTHON SCRIPT
#------------------------------------------------------
# The porgram will look for images in the same folder
# as this Python file.
script_dir = Path(__file__).resolve().parent
cover_path = script_dir / "Baboon.tiff"
logo_path = script_dir / "FAIX.png"

#-----------------------------------------------------
# STEP 1 : LOAD IMAGES
#-----------------------------------------------------
# Load the cover image in RGB format
# Load the logo image in grayscale and convert it to binary
def load_rgb_image(path, size=(512, 512)):
    img = Image.open(path).convert("RGB").resize(size)
    return np.array(img, dtype=np.uint8)

def load_binary_logo(path, size=(64, 64)):
    img = Image.open(path).convert("L").resize(size, Image.Resampling.NEAREST)
    gray = np.array(img, dtype=np.uint8)

    binary = (gray > 85).astype(np.uint8)   # choosen to preserve the FAIX logo shape more clear 

    return gray, binary

#------------------------------------------------------
# STEP 2: RGB <-> YCbCr
#------------------------------------------------------
def rgb_to_ycbcr(rgb):
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.5 * b 
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g + 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=2)

def ycbcr_to_rgb(ycbcr):
    y = ycbcr[:, :, 0]
    cb = ycbcr[:, :, 1] - 128.0
    cr = ycbcr [:, :, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack([r, g, b], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)

#-------------------------------------------------------
# STEP 3: 2D DCT
#-------------------------------------------------------
# DCT converts the block into frequency coefficients.
# Inverse DCT reconstructs the block back to image form
def dct2(block):
    return dctn(block.astype(np.float64), type=2, norm="ortho")

def idct2(block):
    return idctn(block.astype(np.float64), type=2, norm="ortho")

#-------------------------------------------------------
# STEP 4: JPEG QUANTIZATION TABLES
#-------------------------------------------------------
# QY is used for the Y channel
# QC is used for the Cb and Cr channels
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

QC = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float64)

#------------------------------------------------------
# STEP 5 : ZIGZAG HELPERS
#------------------------------------------------------
# JPEG reads 8x8 coefficients in zigzag order
# This places low-frequency values first and high-frequency later
def zigzag_indices(n=8):
    order = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r = min(s, n - 1)
            c = s - r
            while r >= 0 and c < n: 
                order.append((r, c))
                r -= 1
                c += 1
        else: 
            c = min(s, n -1)
            r = s - c
            while c >= 0 and r < n:
                order.append((r, c))
                r += 1
                c -= 1
    return order

ZZ = zigzag_indices(8)

def zigzag(block): 
    return np.array([block[r, c] for r, c in ZZ], dtype=np.int32)

def inverse_zigzag(vector):
    block = np.zeros((8, 8), dtype=np.int32)
    for value, (r, c) in zip(vector, ZZ):
        block[r, c] = int(value)
    return block

#------------------------------------------------------
# STEP 6: METRICS
#------------------------------------------------------
# MSE and ABE measure the difference between two images
# Enhanced error image make small differences easier to see.
def mse(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff ** 2))

def abe(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(np.abs(diff)))

def enhanced_error_image(a, b, factor=8):
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)) * factor
    return np.clip(diff, 0, 255).astype(np.uint8)

#----------------------------------------------------
# STEP 7: QUANTIZE ALL 8x8 BLOCKS
#----------------------------------------------------
# Apply DCT and quantization to every 8x8 block
# in the Y, Cb and Cr channels
def quantize_image_blocks(ycbcr):
    h, w, _ = ycbcr.shape
    blocks_y, blocks_x = h // 8, w // 8
    qblocks = np.zeros((blocks_y, blocks_x, 3, 8, 8), dtype=np.int32)

    for by in range(blocks_y):
        for bx in range(blocks_x):
            r0, r1 = by * 8, by * 8 + 8
            c0, c1 = bx * 8, bx * 8 + 8
            for ch in range(3):
                block = ycbcr[r0:r1, c0:c1, ch] - 128.0
                coeff = dct2(block)
                table = QY if ch == 0 else QC 
                qblocks[by, bx, ch] = np.round(coeff / table).astype(np.int32)
    return qblocks

#---------------------------------------------------
# STEP 8: RECONSTRUCT RGB IMAGE FROM QUANTIZE BLOCKS
#---------------------------------------------------
# Dequantize the coeffiecient and reconstruct the image 
# using inverse DCT
def reconstruct_from_qblocks(qblocks):
    blocks_y, blocks_x = qblocks.shape[:2]
    ycbcr = np.zeros((blocks_y * 8, blocks_x * 8, 3), dtype=np.float64)

    for by in range(blocks_y):
        for bx in range(blocks_x):
            r0, r1 = by * 8, by * 8 + 8
            c0, c1 = bx * 8, bx * 8 + 8
            for ch in range(3):
                table = QY if ch == 0 else QC
                dequant = qblocks[by, bx, ch].astype(np.float64) * table
                block = idct2(dequant) + 128.0
                ycbcr[r0:r1, c0:c1, ch] = block
    return ycbcr_to_rgb(ycbcr)

#---------------------------------------------------
# STEP 9: FIND THE LAST NON-ZERO AC COEFFICIENT
#---------------------------------------------------
# Search fro the end of zigzag order and find the last non-zero AC coeff
def find_last_nonzero_ac(blocks_3ch):
    for ch in range(2, -1, -1):
        vec = zigzag(blocks_3ch[ch])
        for pos in range(63, 0, -1):
            if vec[pos] !=0:
                return ch, pos
    return -1, -1

#---------------------------------------------------
# STEP 10: FORCE PARITY TO MATCH THE WATERMARK BIT
#---------------------------------------------------
# Modify the coefficient so that its parity matches
# the watermark bit
def set_parity(value, bit):
    sign = 1 if value >= 0 else -1
    mag = abs(int(value))
    if mag == 0:
        mag = 1
    if mag % 2 != bit:
        mag += 1
    return sign * mag

#--------------------------------------------------
# STEP 11: EMBED ONE BIT PER 8x8x3 BLOCK
#--------------------------------------------------
# For each watermark bit, find one coefficient position 
# and adjust its parity
def embed_watermark(qblocks, bits):
    wm_blocks = qblocks.copy()
    key_positions = []
    flat_bits = bits.flatten()
    blocks_x = wm_blocks.shape[1]

    for idx, bit in enumerate(flat_bits):
        by = idx // blocks_x
        bx = idx % blocks_x
        ch, pos = find_last_nonzero_ac(wm_blocks[by, bx])
        key_positions.append((ch, pos))

        if ch == -1:
            continue

        vec = zigzag(wm_blocks[by, bx, ch])
        vec[pos] = set_parity(int(vec[pos]), int(bit))
        wm_blocks[by, bx, ch] = inverse_zigzag(vec)

    return wm_blocks, key_positions

#-------------------------------------------------------
# STEP 12: EXTRACT WATERMARK USING THE ORIGINAL KEY
#-------------------------------------------------------
# Use the saved positions to read back the watermark bits
# from the quantized blocks
def extract_watermark(qblocks, key_positions, logo_shape=(64, 64)):
    bits = []
    blocks_x = qblocks.shape[1]

    for idx, (ch, pos) in enumerate(key_positions):
        by = idx // blocks_x
        bx = idx % blocks_x

        if ch == -1:
            bits.append(0)
            continue

        vec = zigzag(qblocks[by, bx, ch])
        bits.append(abs(int(vec[pos])) % 2)

    return np.array(bits, dtype=np.uint8).reshape(logo_shape)

#----------------------------------------------------------
# STEP 13: CHECK THE INPUT FILES
#----------------------------------------------------------
# Stop the program early if the required images arent found
if not cover_path.exists():
    raise FileExistsError(
        f"Cover image not found: {cover_path}\n"
        f"Please put 'Baboon.tiff' in the same folder as this Python script."
    )

#----------------------------------------------------------
# STEP 14: LOAD THE COVER IMAGE AND THE 64x64 LOGO
#----------------------------------------------------------
# Prepare the cover image, binary watermaruk bits,
# and display version of the logo
cover_rgb = load_rgb_image(cover_path, size=(512, 512))
logo_gray, logo_bits = load_binary_logo(logo_path, size=(64, 64))
logo_display = (logo_bits * 255).astype(np.uint8)

#----------------------------------------------------------
# STEP 15: JPEG-LIKE RECONSTRUCTION BEFORE WATERMARKING 
#----------------------------------------------------------
# Reconstruct the image once before watermarking
# to measure the JPEG-like compression error
cover_ycbcr = rgb_to_ycbcr(cover_rgb)
qblocks_original = quantize_image_blocks(cover_ycbcr)
jpeg_like_rgb = reconstruct_from_qblocks(qblocks_original)

mse_jpeg = mse(cover_rgb, jpeg_like_rgb)
abe_jpeg = abe(cover_rgb, jpeg_like_rgb)
print(f"MSE after JPEG-LIKE reconstruction: {mse_jpeg:.4f}")
print(f"ABE after JPEG-LIKE reconstruction: {abe_jpeg:.4f}")

#----------------------------------------------------------
# STEP 16: EMBED THE BINARY WATERMARK
#----------------------------------------------------------
# Embed the watermark bits into the quantized blocks
# and reconstruct the watermarked image
wm_qblocks, key_positions = embed_watermark(qblocks_original, logo_bits)
watermarked_rgb = reconstruct_from_qblocks(wm_qblocks)

mse_wm = mse(cover_rgb, watermarked_rgb)
abe_wm = abe(cover_rgb, watermarked_rgb)
print(f"MSE after watermark embedding: {mse_wm:.4f}")
print(f"ABE after watermark embedding: {abe_wm:.4f}")

#-------------------------------------------------------------
# STEP 17: EXTRACT THE WATERMARK FROM THE WATERMARKED IMAGE
#-------------------------------------------------------------
# Quantize the watermarked image again and recover
# the watermark using the stored key positions
watermarked_ycbcr = rgb_to_ycbcr(watermarked_rgb)
qblocks_extracted = quantize_image_blocks(watermarked_ycbcr)
extracted_bits = extract_watermark(qblocks_extracted, key_positions, logo_shape=(64, 64))
extracted_display = (extracted_bits * 255).astype(np.uint8)

bit_accuracy = float(np.mean(extracted_bits == logo_bits) * 100.0)
print(f"Watermark extraction accuracy: {bit_accuracy:.2f}")

#--------------------------------------------------------------
# STEP 18: BUILD ERROR IMAGES
#--------------------------------------------------------------
# Create enhanced error images to show difference
# more clearly
jpeg_error = enhanced_error_image(cover_rgb, jpeg_like_rgb, factor=8)
wm_error = enhanced_error_image(cover_rgb, watermarked_rgb, factor=8)

#--------------------------------------------------------------
# STEP 19: DISPLAY THE RESULTS
#--------------------------------------------------------------
# Show the original imagem reconstruction result, 
# watermark result and extracted logo
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(cover_rgb)
plt.title("Original Cover")
plt.axis("Off")

plt.subplot(2, 3, 2)
plt.imshow(jpeg_like_rgb)
plt.title("JPEG-like Reconstruction")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(jpeg_error)
plt.title("Enhanced Error after JPEG")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(logo_display, cmap="gray")
plt.title("Binary Watermark Logo")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(watermarked_rgb)
plt.title("Watermarked Image")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(wm_error)
plt.title("Enhanced Error after Watermark")
plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(logo_display, cmap="gray")
plt.title("Original Binary Logo")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(extracted_display, cmap="gray")
plt.title("Extracted Binary Logo")
plt.axis("off")

plt.tight_layout()
plt.show()