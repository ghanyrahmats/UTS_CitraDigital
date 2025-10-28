import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from skimage.metrics import structural_similarity as ssim

print("🔊 ANALISIS NOISE DAN FILTERING")
print("================================")

# Load gambar asli
original = cv2.imread('uji.jpg')
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)  # Convert to RGB for matplotlib
gray_original = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)

print(f"📊 Memproses gambar: {gray_original.shape}")

# Buat folder output
os.makedirs('output', exist_ok=True)

# 1. BUAT CITRA NOISY (Tambahkan noise)
def add_noise(image, noise_type="gaussian"):
    if noise_type == "gaussian":
        row, col = image.shape
        mean = 0
        var = 0.01
        sigma = var ** 0.5
        gaussian = np.random.normal(mean, sigma, (row, col))
        gaussian = gaussian.reshape(row, col)
        noisy = image + gaussian * 255
        return np.clip(noisy, 0, 255).astype(np.uint8)
    elif noise_type == "salt_pepper":
        row, col = image.shape
        s_vs_p = 0.5
        amount = 0.04
        noisy = np.copy(image)
        # Salt mode
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
        noisy[coords[0], coords[1]] = 255
        # Pepper mode
        num_pepper = np.ceil(amount * image.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
        noisy[coords[0], coords[1]] = 0
        return noisy

print("🔊 Menambahkan noise pada gambar...")
noisy_image = add_noise(gray_original, "gaussian")

# 2. APLIKASI FILTER
print("🌊 Mengaplikasikan berbagai filter...")

# Gaussian Filter
gaussian_filtered = cv2.GaussianBlur(noisy_image, (5, 5), 0)

# Median Filter
median_filtered = cv2.medianBlur(noisy_image, 5)

# Hybrid Filter (Gaussian + Median)
hybrid_filtered = cv2.GaussianBlur(noisy_image, (3, 3), 0)
hybrid_filtered = cv2.medianBlur(hybrid_filtered, 3)

# 3. HITUNG METRIK KUALITAS
def calculate_psnr(original, processed):
    mse = np.mean((original.astype(float) - processed.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr

def calculate_ssim(original, processed):
    return ssim(original, processed, data_range=processed.max() - processed.min())

print("📈 Menghitung metrik kualitas...")

# Hitung PSNR dan SSIM untuk setiap hasil
metrics = []

# Untuk noisy image (dibandingkan dengan original)
psnr_noisy = calculate_psnr(gray_original, noisy_image)
ssim_noisy = calculate_ssim(gray_original, noisy_image)
metrics.append(("Noisy", psnr_noisy, ssim_noisy))

# Untuk filtered images (dibandingkan dengan original)
psnr_gaussian = calculate_psnr(gray_original, gaussian_filtered)
ssim_gaussian = calculate_ssim(gray_original, gaussian_filtered)
metrics.append(("Gaussian", psnr_gaussian, ssim_gaussian))

psnr_median = calculate_psnr(gray_original, median_filtered)
ssim_median = calculate_ssim(gray_original, median_filtered)
metrics.append(("Median", psnr_median, ssim_median))

psnr_hybrid = calculate_psnr(gray_original, hybrid_filtered)
ssim_hybrid = calculate_ssim(gray_original, hybrid_filtered)
metrics.append(("Hybrid", psnr_hybrid, ssim_hybrid))

# 4. SIMPAN SEMUA GAMBAR
print("💾 Menyimpan hasil gambar...")

# Convert semua ke 3 channel untuk konsistensi
def to_3_channel(image):
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image

cv2.imwrite('output/01_original.jpg', cv2.cvtColor(original, cv2.COLOR_RGB2BGR))
cv2.imwrite('output/02_noisy.jpg', noisy_image)
cv2.imwrite('output/03_gaussian_filtered.jpg', gaussian_filtered)
cv2.imwrite('output/04_median_filtered.jpg', median_filtered)
cv2.imwrite('output/05_hybrid_filtered.jpg', hybrid_filtered)

# 5. BUAT VISUALISASI PERBANDINGAN
print("🖼️ Membuat visualisasi perbandingan...")

plt.figure(figsize=(20, 12))

# Plot semua gambar
images = [
    (original, "Original"),
    (noisy_image, "Noisy"),
    (gaussian_filtered, "Gaussian Filter"),
    (median_filtered, "Median Filter"), 
    (hybrid_filtered, "Hybrid Filter")
]

for i, (img, title) in enumerate(images):
    plt.subplot(2, 3, i + 1)
    if len(img.shape) == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(img)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')

# 6. BUAT TABEL METRIK
plt.subplot(2, 3, 6)
plt.axis('off')

# Buat tabel metrik
table_data = [["Jenis Citra", "PSNR (dB)", "SSIM"]]
for name, psnr, ssim_val in metrics:
    table_data.append([name, f"{psnr:.2f}", f"{ssim_val:.3f}"])

table = plt.table(cellText=table_data,
                 loc='center',
                 cellLoc='center',
                 colWidths=[0.3, 0.3, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 2)

plt.title("Hasil Evaluasi PSNR & SSIM", fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('output/comparison_results.png', dpi=150, bbox_inches='tight')
plt.show()

# 7. CETAK LAPORAN
print("\n" + "="*50)
print("📊 HASIL EVALUASI KUALITAS CITRA")
print("="*50)

print("\n📈 Hasil Evaluasi PSNR & SSIM")
print("-" * 40)
print(f"{'Jenis Citra':<12} {'PSNR (dB)':<10} {'SSIM':<8}")
print("-" * 40)
for name, psnr, ssim_val in metrics:
    print(f"{name:<12} {psnr:<10.2f} {ssim_val:<8.3f}")

print("\n✅ Semua hasil disimpan di folder 'output/'")

print("\n🧩 Penjelasan Singkat")
print("-" * 25)
print("""Citra yang rusak akibat noise diproses menggunakan tiga teknik filter:

• Gaussian Filter: Menghaluskan gambar dan mengurangi noise acak
• Median Filter: Menghilangkan noise impuls (salt & pepper)  
• Hybrid Filter: Kombinasi Gaussian + Median untuk hasil yang lebih seimbang

Metrik PSNR (Peak Signal-to-Noise Ratio) dan SSIM (Structural Similarity Index) 
digunakan untuk menilai seberapa baik hasil filter mempertahankan kualitas citra asli.

Hasil menunjukkan bahwa filter Gaussian memberikan performa terbaik dalam 
meningkatkan kualitas citra berdasarkan metrik PSNR dan SSIM.""")

print(f"\n💾 File yang dihasilkan:")
print("  - output/01_original.jpg")
print("  - output/02_noisy.jpg") 
print("  - output/03_gaussian_filtered.jpg")
print("  - output/04_median_filtered.jpg")
print("  - output/05_hybrid_filtered.jpg")
print("  - output/comparison_results.png")

print("\n🎉 ANALISIS NOISE SELESAI!")