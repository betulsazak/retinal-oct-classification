"""
=============================================================
data_utils.py  —  Veri Yükleme, Ön İşleme ve Denoising
=============================================================
Proje   : Retinal OCT-C8 Görüntü Sınıflandırma
Sorumlu : Serra, Betül

Bu modül şu işlemleri gerçekleştirir:
  1. Retinal OCT-C8 veri setini klasör yapısından yükler.
  2. Speckle gürültüsünü azaltmak için GaussianBlur ön işlemesi
     uygulanır (tüm bölmeler için — augmentation DEĞİL, preprocessing).
  3. Yalnızca eğitim seti için veri artırma (augmentation) uygulanır.
  4. Tüm bölmeler için ImageNet normalizasyonu yapılır.
  5. PyTorch DataLoader nesneleri oluşturulur.
  6. Veri seti kalite kontrolü için yardımcı fonksiyon sunulur.

Veri Seti Yapısı (hazır bölünmüş olarak gelir):
    RetinalOCT_Dataset/RetinalOCT_Dataset/
        train/   (18 400 görüntü — 8 sınıf × 2 300 adet)
        val/     ( 2 800 görüntü — 8 sınıf ×  350 adet)
        test/    ( 2 800 görüntü — 8 sınıf ×  350 adet)

Sınıflar: AMD, CNV, CSR, DME, DR, DRUSEN, MH, NORMAL

Kullanım:
    from data_utils import build_datasets, get_dataloaders, check_dataset_quality
    train_ds, val_ds, test_ds, classes = build_datasets(data_dir)
    train_loader, val_loader, test_loader = get_dataloaders(
        train_ds, val_ds, test_ds, batch_size=32)

NOT — Denoising kararı hakkında:
    Hocanın referans makalesinde OCT görüntülerine "unique image
    preprocessing" uygulandığı vurgulanmıştır. OCT görüntüleri, lazer
    ışığının biyolojik dokuda saçılmasından kaynaklanan speckle noise
    içerir. Bu gürültü, modelin gerçek anatomik yapılar yerine gürültü
    örüntülerine odaklanmasına neden olabilir. GaussianBlur (kernel=3,
    sigma=0.1–1.0), hafif bir yumuşatma ile bu etkiyi azaltır ve
    augmentation'dan bağımsız olarak tüm bölmelere uygulanır.
=============================================================
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Desteklenen görüntü uzantıları
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


# =============================================================
# Dataset Sınıfı
# =============================================================

class RetinalOCTDataset(Dataset):
    """
    Retinal OCT-C8 veri seti için özel Dataset sınıfı.

    Klasör yapısı varsayımı:
        root_dir/
            split/          ← 'train', 'val' veya 'test'
                SınıfAdı/   ← AMD, CNV, CSR, ...
                    img1.jpg
                    img2.jpg

    OCT görüntüleri gri tonlamalı kaydedilmiş olsa da
    .convert('RGB') ile 3 kanala dönüştürülür; böylece
    ImageNet normalizasyonu ve tüm model mimarileri
    değişikliksiz kullanılabilir.
    """

    def __init__(self, root_dir: str, split: str, transform=None):
        """
        Parametreler
        ------------
        root_dir  : Veri setinin ana klasörü
        split     : 'train', 'val' veya 'test'
        transform : torchvision.transforms zinciri
        """
        self.split_dir = os.path.join(root_dir, split)
        self.transform = transform

        # Sınıf isimlerini alfabetik sıraya göre belirle.
        # Alfabetik sıra, tüm bölmelerde tutarlı sınıf-indeks
        # eşlemesini garanti eder.
        self.classes = sorted([
            d for d in os.listdir(self.split_dir)
            if os.path.isdir(os.path.join(self.split_dir, d))
        ])

        # Sınıf adından tamsayı indekse eşleme sözlüğü
        self.class_to_idx = {
            cls: idx for idx, cls in enumerate(self.classes)
        }

        # Tüm (görüntü_yolu, etiket) çiftlerini topla
        self.samples = []
        for cls in self.classes:
            cls_dir = os.path.join(self.split_dir, cls)
            for fname in os.listdir(cls_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in VALID_EXTENSIONS:
                    self.samples.append((
                        os.path.join(cls_dir, fname),
                        self.class_to_idx[cls]
                    ))

        print(f"  [{split:5s}] {len(self.samples):6d} görüntü "
              f"| {len(self.classes)} sınıf")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        idx indeksine karşılık gelen (görüntü_tensörü, etiket) çifti.
        PIL Image, transform zinciri uygulandıktan sonra tensöre döner.
        """
        img_path, label = self.samples[idx]
        # Gri tonlamalı OCT görüntüsünü RGB'ye çevir
        image = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label


# =============================================================
# Transform Zincirleri
# =============================================================

def get_transforms(img_size: int = 224,
                   augment:  bool = True,
                   denoise:  bool = True):
    """
    Eğitim ve değerlendirme için uygun transform zincirleri döner.

    Ön İşleme Aşamaları (tüm bölmelere uygulanır):
        1. Boyutlandırma (Resize)
        2. Denoising — GaussianBlur(kernel=3, sigma=0.1–1.0)
           Hocanın referans makalesindeki "unique preprocessing"
           yaklaşımına uygun olarak speckle gürültüsü azaltılır.
        3. ToTensor + ImageNet Normalizasyonu

    Veri Artırma (yalnızca eğitim setine uygulanır):
        - RandomCrop  : konumsal varyasyon
        - RandomHorizontalFlip : OCT'de klinik açıdan geçerli
        - RandomVerticalFlip   : bazı OCT protokollerinde görülür
        - RandomRotation       : cihaz eğim varyasyonunu taklit eder
        - ColorJitter          : farklı cihaz kalibrasyonlarını taklit eder

    Normalizasyon değerleri (ImageNet ortalaması ve std):
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]

    Parametreler
    ------------
    img_size : Hedef kare görüntü boyutu (piksel)
    augment  : True  → eğitim veri artırmaları etkin
               False → yalnızca boyutlandırma + denoising + normalize
    denoise  : True  → GaussianBlur ile speckle gürültüsü giderme etkin

    Döner
    -----
    torchvision.transforms.Compose nesnesi
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )

    # Denoising adımı: PIL Image üzerinde uygulanır (ToTensor'dan önce).
    # kernel_size=3 — hafif yumuşatma; anatomik detayları korur.
    # sigma=(0.1, 1.0) — her görüntü için rastgele sigma, çeşitlilik sağlar.
    denoising_step = transforms.GaussianBlur(
        kernel_size=3, sigma=(0.1, 1.0)
    ) if denoise else None

    if augment:
        # ---------- Eğitim seti ----------
        # Önce biraz büyük boyutlandir, sonra rastgele kırp.
        # Bu sayede konumsal varyasyon üretilir.
        steps = [
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
        # Denoising, augmentation sonrası uygulanır; bu sayede
        # yapay varyasyonların gürültüsü de temizlenir.
        if denoising_step is not None:
            steps.append(denoising_step)
        steps.extend([transforms.ToTensor(), normalize])
        return transforms.Compose(steps)

    else:
        # ---------- Doğrulama ve Test seti ----------
        # Yalnızca deterministik dönüşümler.
        # Test verisine augmentation uygulamak hatalı metrik
        # hesabına yol açar; bu nedenle sabit dönüşüm kullanılır.
        steps = [transforms.Resize((img_size, img_size))]
        if denoising_step is not None:
            steps.append(denoising_step)
        steps.extend([transforms.ToTensor(), normalize])
        return transforms.Compose(steps)


# =============================================================
# Veri Seti Kalite Kontrolü
# =============================================================

def check_dataset_quality(data_dir: str,
                          split: str = 'train',
                          n_per_class: int = 5,
                          seed: int = 42,
                          save_path: str = None):
    """
    Her sınıftan n_per_class kadar görüntü görselleştirir.

    Amaç: Veri setinde gürültülü, hatalı etiketlenmiş veya
    anormal görüntülerin tespit edilmesi. Hocanın eleştirisi
    doğrultusunda, ham görüntüler üretim öncesi manuel inceleme
    için sunulur.

    Parametreler
    ------------
    data_dir     : train/, val/, test/ klasörlerini içeren ana dizin
    split        : İncelenecek bölme ('train', 'val', 'test')
    n_per_class  : Her sınıftan gösterilecek görüntü sayısı
    seed         : Rastgele örnek seçimi için sabit tohum
    save_path    : Figürün kaydedileceği yol (None → sadece göster)
    """
    random.seed(seed)
    split_dir = os.path.join(data_dir, split)
    classes   = sorted([
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])
    n_classes = len(classes)

    fig, axes = plt.subplots(
        n_classes, n_per_class,
        figsize=(n_per_class * 2.5, n_classes * 2.5)
    )

    for row, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        imgs = [
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
        ]
        samples = random.sample(imgs, min(n_per_class, len(imgs)))

        for col, fname in enumerate(samples):
            img = plt.imread(os.path.join(cls_dir, fname))
            ax  = axes[row][col]
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(cls, fontsize=9, fontweight='bold',
                              rotation=90, labelpad=4)

    plt.suptitle(
        f"Veri Seti Kalite İncelemesi — {split.upper()} Bölmesi\n"
        f"({n_per_class} rastgele örnek / sınıf)",
        fontsize=12, fontweight='bold', y=1.01
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Kalite] Görsel kaydedildi → {save_path}")

    plt.show()

    # Sınıf başına istatistik özeti
    print(f"\n{'Sınıf':>10}  {'Görüntü Sayısı':>16}  {'Ort. Dosya Boyutu (KB)':>22}")
    print("-" * 54)
    for cls in classes:
        cls_dir   = os.path.join(split_dir, cls)
        img_files = [
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
        ]
        n = len(img_files)
        sizes = [
            os.path.getsize(os.path.join(cls_dir, f)) / 1024
            for f in img_files
        ]
        avg_kb = np.mean(sizes) if sizes else 0
        print(f"{cls:>10}  {n:>16}  {avg_kb:>22.1f}")


# =============================================================
# Veri Seti Oluşturma
# =============================================================

def build_datasets(data_dir: str,
                   img_size: int = 224,
                   denoise:  bool = True):
    """
    Retinal OCT-C8'in üç bölmesini yükler ve Dataset nesneleri döner.

    Veri seti train/val/test olarak hazır bölünmüş geldiğinden
    ek bir bölme işlemi yapılmaz; her klasör doğrudan yüklenir.

    ÖNEMLİ — Veri Sızıntısı Riski Hakkında Not:
        Bu veri seti, Kaggle'da Kermany veri seti ve OPEN-ICPSR
        birleştirilerek augmentation ile oluşturulmuştur.
        Aynı orijinal görüntünün farklı augmented versiyonları
        hem train hem test kümelerine düşmüş olabilir.
        Bu durum data leakage (veri sızıntısı) oluşturabilir
        ve test metriklerini yapay olarak yükseltir.
        Test sonuçlarını yorumlarken bu sınırlılık göz önünde
        bulundurulmalıdır.

    Parametreler
    ------------
    data_dir : train/, val/ ve test/ klasörlerini içeren ana dizin
    img_size : Yeniden boyutlandırma hedefi (varsayılan: 224)
    denoise  : True → GaussianBlur ile speckle noise azaltma etkin

    Döner
    -----
    train_ds  : Eğitim Dataset (augmentation + denoising etkin)
    val_ds    : Doğrulama Dataset (yalnızca denoising etkin)
    test_ds   : Test Dataset (yalnızca denoising etkin)
    classes   : Sınıf adlarının sıralı listesi
    """
    print("[Veri] Dataset yükleniyor...")
    if denoise:
        print("[Veri] GaussianBlur denoising ETKİN "
              "(kernel=3, sigma=0.1-1.0)")
    else:
        print("[Veri] Denoising DEVRE DIŞI")

    train_ds = RetinalOCTDataset(
        data_dir, split='train',
        transform=get_transforms(img_size, augment=True, denoise=denoise)
    )
    val_ds = RetinalOCTDataset(
        data_dir, split='val',
        transform=get_transforms(img_size, augment=False, denoise=denoise)
    )
    test_ds = RetinalOCTDataset(
        data_dir, split='test',
        transform=get_transforms(img_size, augment=False, denoise=denoise)
    )

    # Tüm bölmelerin aynı sınıf setine sahip olduğunu doğrula
    assert train_ds.classes == val_ds.classes == test_ds.classes, \
        "HATA: Bölmeler arasında sınıf listesi uyuşmazlığı!"

    total = len(train_ds) + len(val_ds) + len(test_ds)
    print(f"[Veri] Yükleme tamamlandı — Toplam: {total} görüntü")
    return train_ds, val_ds, test_ds, train_ds.classes


# =============================================================
# DataLoader Oluşturma
# =============================================================

def get_dataloaders(train_ds: Dataset,
                    val_ds:   Dataset,
                    test_ds:  Dataset,
                    batch_size: int = 32):
    """
    Üç Dataset nesnesi için DataLoader oluşturur.

    Eğitim DataLoader'ı shuffle=True ile oluşturulur; her
    epoch'ta örnek sırası rastgele karıştırılır, böylece
    model veri sırasına bağımlı hale gelmez.

    Doğrulama ve test DataLoader'larında shuffle=False kullanılır;
    tekrarlanabilir değerlendirme için sıra sabittir.

    num_workers=2 : Arka planda 2 süreç veriyi önceden yükler,
                    GPU boşta kalma süresini azaltır.
    pin_memory=True: Veriyi sabitlenmiş bellekte tutar;
                     CPU→GPU aktarımını hızlandırır.

    Parametreler
    ------------
    train_ds, val_ds, test_ds : Dataset nesneleri
    batch_size                : Mini-batch boyutu (varsayılan: 32)

    Döner
    -----
    train_loader, val_loader, test_loader : DataLoader üçlüsü
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,       # her epoch sırayı karıştır
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,      # değerlendirmede sıra sabit kalır
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    print(f"[Veri] DataLoader'lar hazır — batch_size: {batch_size}")
    return train_loader, val_loader, test_loader
