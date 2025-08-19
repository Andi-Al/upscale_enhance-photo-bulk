import cv2
import numpy as np
import os
import sys
from PIL import Image, ImageEnhance
from tqdm import tqdm
from glob import glob
from multiprocessing import Pool, cpu_count

# --- KONFIGURASI ---
INPUT_DIR = "./"
OUTPUT_DIR = "./upscale/"
SCALE_FACTOR = 4
SUPPORTED_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"]

def enhance_image(img):
    """
    Meningkatkan kualitas gambar dengan menyesuaikan kontras, kecerahan, dan ketajaman.
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.2)
    
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(1.1)
    
    enhancer = ImageEnhance.Sharpness(pil_img)
    pil_img = enhancer.enhance(1.3)
    
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def process_and_upscale_image(image_path):
    """
    Fungsi pekerja (worker) untuk memproses satu gambar.
    Membaca, menghilangkan noise, meningkatkan, memperbesar skala, dan menyimpan gambar.
    """
    filename = os.path.basename(image_path)
    # Pesan ini akan muncul di atas progress bar utama, memberi tahu file mana yang sedang dikerjakan.
    tqdm.write(f"▶️  Memulai proses untuk: {filename}...")
    try:
        output_path = os.path.join(OUTPUT_DIR, f"enhanced_upscaled_{filename}")

        img = cv2.imread(image_path)
        if img is None:
            return f"❌ Error: Gagal membaca gambar dari {image_path}"

        # --- Denoising di awal (opsional, jika gambar asli noise) ---
        img_denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)

        # Lanjutkan proses enhancement dari gambar yang sudah di-denoise
        img_enhanced = enhance_image(img_denoised)
        
        height, width = img_enhanced.shape[:2]
        new_width = int(width * SCALE_FACTOR)
        new_height = int(height * SCALE_FACTOR)
        
        # --- Menggunakan interpolasi Lanczos4 untuk kualitas upscale lebih baik ---
        upscaled = cv2.resize(img_enhanced, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
        
        cv2.imwrite(output_path, upscaled)
        # Mengembalikan pesan sukses yang lebih informatif
        return f"✅ Selesai: {filename}"
    except Exception as e:
        return f"❌ Error pada file {filename}: {e}"

def main():
    """
    Fungsi utama untuk mengelola proses secara paralel.
    """
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Direktori input '{INPUT_DIR}' tidak ditemukan.")
        sys.exit(1)
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Mencari file gambar...")
    image_files = []
    for ext in SUPPORTED_EXTENSIONS:
        image_files.extend(glob(os.path.join(INPUT_DIR, ext)))

    if not image_files:
        print("Tidak ada gambar yang ditemukan di direktori input.")
        return

    num_images = len(image_files)
    num_workers = max(1, cpu_count() - 1) 
    print(f"Ditemukan {num_images} gambar. Memulai pemrosesan paralel menggunakan {num_workers} worker...")

    # Menggunakan multiprocessing Pool untuk memproses gambar secara paralel
    with Pool(processes=num_workers) as pool:
        # tqdm akan menampilkan satu progress bar utama untuk keseluruhan proses
        results = list(tqdm(pool.imap_unordered(process_and_upscale_image, image_files), total=num_images, desc="Overall Progress"))

    # Memeriksa dan mencetak hasil dari setiap proses
    error_count = 0
    success_count = 0
    print("\n--- Laporan Detail Proses ---")
    for result in results:
        # Mencetak semua hasil (baik sukses maupun error) agar terlihat jelas
        tqdm.write(result)
        if "Error" in result or "Gagal" in result or "❌" in result:
            error_count += 1
        else:
            success_count += 1

    print("\n--- Ringkasan Akhir ---")
    print(f"✅ Pemrosesan selesai!")
    print(f"Total gambar berhasil diproses: {success_count}/{num_images}")
    if error_count > 0:
        print(f"Jumlah gambar yang gagal: {error_count}")
    print(f"📁 Output disimpan di: {OUTPUT_DIR}")
    print("🎉 Semua tugas selesai!")

if __name__ == "__main__":
    # Memastikan program dijalankan sebagai skrip utama,
    # penting untuk stabilitas multiprocessing.
    main()
