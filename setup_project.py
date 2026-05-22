"""
=============================================================
setup_project.py  —  Veri Seti Kurulumu, Doğrulama ve Analiz
=============================================================
Proje   : Retinal OCT-C8 Görüntü Sınıflandırma

Bu script şu işlemleri gerçekleştirir:
  1. Kaggle API kimlik bilgilerini yapılandırır.
  2. Retinal OCT-C8 veri setini Kaggle'dan indirir (≈1.5 GB).
  3. Veri setinin klasör yapısını doğrular.
  4. Sınıf ve bölme bazlı görüntü sayılarını raporlar.
  5. Sınıf dağılımını ve örnek görüntüleri görselleştirir.
  6. Veri seti kalite analizi ve sızıntı riski değerlendirmesi yapar.
  7. Denoising öncesi/sonrası görsel karşılaştırması sunar.

Ön koşul:
  - kaggle.json dosyası retinalOCT/ klasöründe bulunmalıdır.
  - Kaggle → Hesabım → API → "Create New Token" ile elde edilir.

Çalıştırma:
  %run "/content/drive/MyDrive/retinalOCT/setup_project.py"
=============================================================
"""

import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from torchvision import transforms

from google.colab import drive

# Google Drive'ı bağla
drive.mount('/content/drive')


# =============================================================
# Yol Tanımları
# =============================================================

DRIVE_ROOT  = "/content/drive/MyDrive/retinalOCT"
OUT_DIR     = os.path.join(DRIVE_ROOT, "yeni")        # tüm çıktılar buraya
DATA_DIR    = os.path.join(DRIVE_ROOT, "retinal-oct-c8",
                           "RetinalOCT_Dataset", "RetinalOCT_Dataset")
KAGGLE_JSON = os.path.join(DRIVE_ROOT, "kaggle.json")

os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================
# Kaggle API Kimlik Bilgisi Yapılandırması
# =============================================================
# kaggle.json dosyası ~/.kaggle/ dizinine kopyalanır.
# Kaggle kütüphanesi bu dosyayı kimlik doğrulaması için okur.

assert os.path.exists(KAGGLE_JSON), (
    "HATA: kaggle.json bulunamadı!\n"
    f"Beklenen konum: {KAGGLE_JSON}\n"
    "Kaggle → Hesabım → API → 'Create New Token' ile\n"
    "indirilen dosyayı retinalOCT/ klasörüne yükleyin."
)

kaggle_dir = os.path.expanduser("~/.kaggle")
os.makedirs(kaggle_dir, exist_ok=True)
shutil.copy(KAGGLE_JSON, os.path.join(kaggle_dir, "kaggle.json"))
# Güvenlik gereği dosya izinleri yalnızca sahibine atanır (Unix 600)
os.chmod(os.path.join(kaggle_dir, "kaggle.json"), 0o600)
print("[Kurulum] kaggle.json yapılandırıldı.")


# =============================================================
# Veri Seti İndirme
# =============================================================
# Veri seti zaten mevcutsa indirme adımı atlanır.
# Bu kontrol, Colab oturumu yeniden başlatıldığında (runtime
# sıfırlandığında) Drive'da kalan veriyi tekrar indirmemek için
# önemlidir — Drive üzerindeki veriye erişim korunur.

if not os.path.isdir(DATA_DIR):
    print("[İndirme] Veri seti indiriliyor (~1.5 GB)...")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.system(
        f"kaggle datasets download "
        f"-d obulisainaren/retinal-oct-c8 "
        f"--path {DATA_DIR} --unzip"
    )
    print("[İndirme] Tamamlandı.")
else:
    print("[İndirme] Veri seti zaten mevcut, atlanıyor.")


# =============================================================
# Veri Seti Yapısını Doğrula
# =============================================================

assert os.path.isdir(DATA_DIR), \
    f"HATA: Veri dizini bulunamadı → {DATA_DIR}"

SPLITS  = ['train', 'val', 'test']
CLASSES = sorted([
    d for d in os.listdir(os.path.join(DATA_DIR, 'train'))
    if os.path.isdir(os.path.join(DATA_DIR, 'train', d))
])

print(f"\n[Veri] Sınıf sayısı : {len(CLASSES)}")
print(f"[Veri] Sınıflar     : {CLASSES}\n")


# =============================================================
# Görüntü Sayılarını Raporla
# =============================================================

VALID_EXT    = {'.jpg', '.jpeg', '.png', '.bmp'}
split_counts = {}

for split in SPLITS:
    split_counts[split] = {}
    for cls in CLASSES:
        cls_path = os.path.join(DATA_DIR, split, cls)
        n = len([
            f for f in os.listdir(cls_path)
            if os.path.splitext(f)[1].lower() in VALID_EXT
        ])
        split_counts[split][cls]      = n
        split_counts[split]['toplam'] = split_counts[split].get('toplam', 0) + n

print(f"{'Sınıf':>12} {'Train':>8} {'Val':>8} {'Test':>8}")
print("-" * 42)
for cls in CLASSES:
    tr = split_counts['train'][cls]
    vl = split_counts['val'][cls]
    te = split_counts['test'][cls]
    print(f"{cls:>12} {tr:>8} {vl:>8} {te:>8}")
print("-" * 42)
print(f"{'TOPLAM':>12} "
      f"{split_counts['train']['toplam']:>8} "
      f"{split_counts['val']['toplam']:>8} "
      f"{split_counts['test']['toplam']:>8}")

# Bölme oranlarını da raporla
total = sum(split_counts[s]['toplam'] for s in SPLITS)
print(f"\n[Bölme Oranları]")
for s in SPLITS:
    pct = split_counts[s]['toplam'] / total * 100
    print(f"  {s:5s}: %{pct:.1f}")


# =============================================================
# Sınıf Dağılımı Grafiği
# =============================================================
# Dengeli bir veri setinde tüm sınıflar eşit sayıda örnek içerir.
# Dengesizlik varsa modelin baskın sınıfa yanlılık göstermesi
# beklenebilir; bu durumda class-weighted loss veya oversampling
# kullanılmalıdır.

fig, ax = plt.subplots(figsize=(12, 5))
x      = range(len(CLASSES))
width  = 0.25
colors = ['steelblue', 'darkorange', 'seagreen']

for i, (split, color) in enumerate(zip(SPLITS, colors)):
    values = [split_counts[split][cls] for cls in CLASSES]
    ax.bar(
        [xi + i * width for xi in x], values, width,
        label=split.capitalize(), color=color, alpha=0.85
    )

ax.set_xticks([xi + width for xi in x])
ax.set_xticklabels(CLASSES, rotation=30, ha='right')
ax.set_title(
    "Sınıf Başına Görüntü Sayısı — Retinal OCT-C8",
    fontsize=13, fontweight='bold'
)
ax.set_ylabel("Görüntü Sayısı")
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=150)
plt.show()
print("[Grafik] class_distribution.png kaydedildi.")


# =============================================================
# Örnek Görüntüler (Ham — Ön İşleme Uygulanmamış)
# =============================================================
# Her sınıftan bir görüntü gösterilir. Gözlemci, görüntü
# kalitesini, bozuk/hatalı örnekleri ve gürültü seviyesini
# değerlendirmelidir.

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, cls in enumerate(CLASSES):
    cls_path = os.path.join(DATA_DIR, 'train', cls)
    imgs     = [f for f in os.listdir(cls_path)
                if os.path.splitext(f)[1].lower() in VALID_EXT]
    if imgs:
        img = plt.imread(os.path.join(cls_path, imgs[0]))
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(cls, fontsize=11, fontweight='bold')
    axes[i].axis('off')

plt.suptitle(
    "Her Sınıftan Örnek Retinal OCT Görüntüsü (Ham — Denoising Öncesi)",
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "sample_images_raw.png"), dpi=150)
plt.show()
print("[Grafik] sample_images_raw.png kaydedildi.")


# =============================================================
# Denoising Karşılaştırması (Ham vs GaussianBlur)
# =============================================================
# OCT görüntülerindeki speckle noise'u gidermek için GaussianBlur
# kullanılır. Bu bölümde her sınıftan bir görüntünün ham hali
# ile denoised hali yan yana gösterilir.
# Gözlem: Kenar detaylarının korunup korunmadığı,
# gürültünün azalıp azalmadığı değerlendirilmelidir.

random.seed(42)
denoise_transform = transforms.GaussianBlur(kernel_size=3, sigma=(0.5, 0.5))

fig, axes = plt.subplots(len(CLASSES), 2,
                         figsize=(7, len(CLASSES) * 2.2))

for i, cls in enumerate(CLASSES):
    cls_path  = os.path.join(DATA_DIR, 'train', cls)
    imgs      = [f for f in os.listdir(cls_path)
                 if os.path.splitext(f)[1].lower() in VALID_EXT]
    fname     = random.choice(imgs)
    pil_img   = Image.open(os.path.join(cls_path, fname)).convert('RGB')
    raw_arr   = np.array(pil_img)
    den_arr   = np.array(denoise_transform(pil_img))

    axes[i][0].imshow(raw_arr, cmap='gray')
    axes[i][0].set_title("Ham" if i == 0 else "", fontsize=9)
    axes[i][0].set_ylabel(cls, fontsize=9, fontweight='bold',
                          rotation=90, labelpad=3)
    axes[i][0].axis('off')

    axes[i][1].imshow(den_arr, cmap='gray')
    axes[i][1].set_title("GaussianBlur (σ=0.5)" if i == 0 else "",
                          fontsize=9)
    axes[i][1].axis('off')

plt.suptitle(
    "Denoising Karşılaştırması: Ham vs GaussianBlur\n"
    "(kernel_size=3, sigma=0.1–1.0 — eğitimde rastgele)",
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "denoising_comparison.png"), dpi=150)
plt.show()
print("[Grafik] denoising_comparison.png kaydedildi.")


# =============================================================
# Veri Seti Kalite ve Sızıntı Riski Değerlendirmesi
# =============================================================
# Bu veri seti, Kaggle'da Kermany (Cell) veri seti ile
# OPEN-ICPSR birleştirilerek augmentation ile 24.000 görüntüye
# tamamlanmıştır.
#
# Potansiyel Riskler:
#   1. Augmented örnekler: Aynı orijinal görüntünün farklı
#      versiyonları hem train hem test'e düşmüş olabilir.
#      Bu durum data leakage oluşturarak test metriklerini
#      yapay olarak yükseltebilir.
#   2. Heterojen görüntüler: Farklı OCT cihazlarından (Spectralis,
#      Cirrus, Topcon vb.) gelen görüntüler farklı noise
#      karakteristiğine sahip olabilir.
#   3. Etiket güvenilirliği: Otomatik etiketleme ile
#      oluşturulmuş kümeler hatalı etiket içerebilir.
#
# Test sonuçları bu sınırlılıklar göz önüne alınarak yorumlanmalıdır.

print("\n" + "=" * 60)
print("VERİ SETİ KALİTE DEĞERLENDİRMESİ")
print("=" * 60)
print(
    "Kaynak   : Kaggle — obulisainaren/retinal-oct-c8\n"
    "Bileşenler: Kermany (Cell) + OPEN-ICPSR + Augmentation\n"
    "\n"
    "Riskler:\n"
    "  • Data Leakage: Augmented versiyonlar farklı bölmelere\n"
    "    düşmüş olabilir → test sonuçları iyimser olabilir.\n"
    "  • Heterojenlik : Farklı OCT cihazlarından gelen görüntüler\n"
    "    farklı noise profili taşır.\n"
    "  • Etiket Gürültüsü: Otomatik etiketleme hataları\n"
    "    model eğitimini olumsuz etkileyebilir.\n"
    "\n"
    "Önlem: Sonuçlar yorumlanırken 'gerçek dünya' performansının\n"
    "bu rakamların altında olabileceği göz önünde bulundurulmalıdır."
)
print("=" * 60)


# =============================================================
# Özet
# =============================================================

print(f"\n[Kurulum] Tüm adımlar tamamlandı.")
print(f"  DRIVE_ROOT  : {DRIVE_ROOT}")
print(f"  DATA_DIR    : {DATA_DIR}")
print(f"  OUT_DIR     : {OUT_DIR}")
print(f"  Sınıf sayısı: {len(CLASSES)}")
print(f"  Kaydedilen grafikler ({OUT_DIR}):")
print(f"    • class_distribution.png")
print(f"    • sample_images_raw.png")
print(f"    • denoising_comparison.png")
