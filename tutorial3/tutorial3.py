from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn
from PIL import Image



#-----------------------------------------------------------
# STEP 0: GET THE FOLDER OF THIS PYTHON SCRIPT
#-----------------------------------------------------------
# This makes the image path safer
# The program will look for Lena2.png in the same folder
# where this .py file is saved
#-----------------------------------------------------------
script_dir = Path(__file__).resolve().parent
image_path = script_dir / "Lena2.png"


#-----------------------------------------------------------
# STEP 1: LOAD THE image_path
#-----------------------------------------------------------
# Open the image, convert it to the resize it
# and return it as a Numpy array with uint8 type
#-----------------------------------------------------------
def load_rgb_image(path: Path, size: tuple[int, int]) -> np.ndarray:
    """Load an image, convert to RGB, resize, and return as uint8 array."""
    img = Image.open(path).convert("RGB").resize(size)
    return np.array(img, dtype=np.uint8)


#-----------------------------------------------------------
# STEP 2: APPLY 2D DCT
#-----------------------------------------------------------
# DCT changes the image from spatial domain to frequency domain.
# We use float64 to make the DCT computation more accurate.
#-----------------------------------------------------------
def dct2(channel: np.ndarray) -> np.ndarray:
    """2D orthonormal DCT."""
    return dctn(channel.astype(np.float64), type=2, norm="ortho")


#------------------------------------------------------------
# STEP 3: APPLY INVERSE 2D DCT
#------------------------------------------------------------
# This converts DCT coefficients back into image pixels.
#------------------------------------------------------------
def idct2(coeffs: np.ndarray) -> np.ndarray:
    """2D orthonormal inverse DCT."""
    return idctn(coeffs, type=2, norm="ortho")


#------------------------------------------------------------
# STEP 4: PROGRESSIVE RECONSTRUCTION
#------------------------------------------------------------
# Keep only the top-loft k x k coefficients for each RGB channel.
# Top-left coefficients usally contain low-frequency information,
# which carries the main visual structure of the image.
#------------------------------------------------------------
def progressive_reconstruct(dct_channels: list[np.ndarray], k: int) -> np.ndarray:
    """Keep only the top-left k x k DCT coefficients for each RGB channel."""
    channels = []

    for coeffs in dct_channels:
        # Create an empty coefficient matrix with the same size
        truncated = np.zeros_like(coeffs)

        # Keep only the top-left k x k coefficients
        truncated[:k, :k] = coeffs[:k, :k]

        # Reconstruct the channel using inverse DCT
        recon = idct2(truncated)

        # Clip values to valid image range [0, 255]
        channels.append(np.clip(recon, 0, 255))

    # Combine R, G, and B channels back into one RGB image
    rgb = np.stack(channels, axis=2)

    # Convert to uint8 so it can be displayed as a normal image
    return rgb.astype(np.uint8)


#------------------------------------------------------------
# STEP 5: CALCULATE MEAN ABSOLUTE ERROE (MAE)
#------------------------------------------------------------
# MAE measures the average absolute difference
# between original image and reconstructed image.
# Smaller MAE means better reconstruction.
#------------------------------------------------------------
def mean_absolute_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


#------------------------------------------------------------
# STEP 6: SET IMAGE SIZE
#------------------------------------------------------------
# Change to (200, 200) if your tutorial requires that size.
#------------------------------------------------------------
size = (512, 512)


#------------------------------------------------------------
# STEP 7: CHECK WETHER THE IMAGE EXISTS
#------------------------------------------------------------
# This helps students understand the error clearly
# if the image file is missing.
#------------------------------------------------------------
if not image_path.exists():
    raise FileNotFoundError(
        f"Image not found: {image_path}\n"
        f"Please put 'Lena2.png' in the same folder as tgis Python script."
    )


#------------------------------------------------------------
# STEP 8: LOAD THE IMAGE
#------------------------------------------------------------
img = load_rgb_image(image_path, size)


#------------------------------------------------------------
# STEP 9: COMPUTE DCT FOR EACH RGB CHANNEL
#------------------------------------------------------------
# img[:, :, 0] = Red
# img[:, :, 1] = Green
# img[:, :, 2] = Blue
#------------------------------------------------------------
dct_channels = [dct2(img[:, :, c]) for c in range(3)]


#------------------------------------------------------------
# STEP 10: FULL RECONSTRUCTION CHECK
#------------------------------------------------------------
# Reconstruct the image using all coefficients.
# The reconstructed image should be almost identical
# to thw original image.
#------------------------------------------------------------
full_recon = np.stack([idct2(ch) for ch in dct_channels], axis=2)
full_recon = np.clip(full_recon, 0, 255).astype(np.uint8)

full_error = mean_absolute_error(img, full_recon)
print(f"Full reconstruction MAE: {full_error:.6f}")


#------------------------------------------------------------
# STEP 11: CHOOSE DIFFERENT k VALUES
#------------------------------------------------------------
# Samll k = fewer coefficients kept = blurrier image
# Large k = more coefficients kept = clearer image
#------------------------------------------------------------
if size == (512, 512):
    k_values = [2, 4, 8, 16, 32, 64, 128, 256]
else:
    k_values = [5, 10, 20, 40, 80, 100, 120, 160]


#------------------------------------------------------------
# STEP 12: PROGRESSIVE RECONSTRUCTION FOR EACH K
#------------------------------------------------------------
errors = []
reconstructions = []

for k in k_values:
    recon = progressive_reconstruct(dct_channels, k)
    reconstructions.append((k, recon))

    error_value = mean_absolute_error(img, recon)
    errors.append(error_value)

    print(f"k = {k:>3}  MAE = {error_value:.4f}")


#-------------------------------------------------------------
# STEP 13: DISPLAY ORIGINAL AND RECONSTRUCTED IMAGES
#-------------------------------------------------------------
num_cols = 3
num_rows = int(np.ceil((len(reconstructions) + 1) / num_cols))

plt.figure(figsize=(12, 4 * num_rows))

# Show original image
plt.subplot(num_rows, num_cols, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

# Show reconstructed images
for i, (k, recon) in enumerate(reconstructions, start=2):
    plt.subplot(num_rows, num_cols, i)
    plt.imshow(recon)
    plt.title(f"Reconstruction k = {k}")
    plt.axis("off")

plt.tight_layout()
plt.show()


#--------------------------------------------------------------
# STEP 14: PLOT THE ERROR GRAPH
#--------------------------------------------------------------
# As k increases, the construction should improve,
# so MAE should decrease.
#--------------------------------------------------------------
plt.figure(figsize=(7, 4.5))
plt.plot(k_values, errors, marker="o")
plt.xlabel("k value")
plt.ylabel("Mean Absolute Error (MAE)")
plt.title("Progressive DCT Reconstruction Error")
plt.grid(True)
plt.show()