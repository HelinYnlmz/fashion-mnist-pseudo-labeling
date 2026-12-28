==========================================================
 Denetimsiz Sınıflandırma - Fashion-MNIST (BLM5110 2. Ödev)
==========================================================

## Açıklama
Fashion-MNIST üzerinde denetimsiz sınıflandırma. Senaryo 1'de 1. ödevin
en başarılı MLP'si (784-256-64, ReLU, lr=0.1) 50.000 etiketli görüntüyle
eğitilir ve 10.000 test görüntüsüyle değerlendirilir. Senaryo 2'de eğitim verisi
PCA ile azaltılır, NumPy ile yazılan K-Means kümelerinden az sayıda etiket açığa
çıkarılır ve MLP sözde etiketlerle eğitilir; küme sayısı k, Elbow yöntemi ve
sınıflandırma başarısıyla belirlenir.

## Gereksinimler
pip install -r requirements.txt

## Çalıştırma
Tüm komutlar proje kök dizininden çalıştırılır.

Doğrulama testleri:
python -m scripts.validate_data   # veri bölme (50k/10k/10k) doğrulaması
python -m scripts.test_pca        # PCA birim testleri
python -m scripts.test_kmeans     # K-Means birim testleri

Deneyler:
python -m scripts.exp_scenario1   # Senaryo 1: 50.000 eğitim -> 10.000 test
python -m scripts.exp_pca_dim     # PCA özellik sayısı seçimi (20, 50, 100, 500)
python -m scripts.exp_alt1_k50    # Alt Senaryo 1: k = 50 küme etiketleme
python -m scripts.exp_alt2_elbow  # Alt Senaryo 2: Elbow + k taraması

exp_pca_dim, doğrulama doğruluğuyla seçilen özellik sayısını log dosyasına
kaydeder; exp_alt1_k50 ve exp_alt2_elbow src/config.py'deki
SELECTED_PCA_COMPONENTS değerini kullanır (--components ile değiştirilebilir).

### Dosya Düzeni
BLM5110_Odev2/
 |- src/                 # MLP, veri, PCA, K-Means, pipeline, çizim modülleri
 |- scripts/             # doğrulama testleri ve deney scriptleri
 |- data/fashion-mnist/  # veri kümesi
 |- results/logs/        # sayısal sonuçlar (.txt)
 |- results/figures/     # grafikler (.png)
 |- report/              # IEEE formatında rapor
 |- requirements.txt
 |- ReadMe.txt
