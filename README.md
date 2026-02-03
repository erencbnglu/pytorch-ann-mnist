#  Handwritten Digit Classification with PyTorch (ANN + MNIST)
Bu proje, **PyTorch ve derin öğrenme temellerini öğrenmek amacıyla geliştirilmiş bir başlangıç çalışmasıdır**.
Amaç, MNIST veri seti üzerinde bir **Artificial Neural Network (ANN)** modeli kurarak eğitim, test ve değerlendirme sürecinin uçtan uca uygulanmasını göstermektir.

---

##  Projenin Amacı

- PyTorch ile sıfırdan bir **Artificial Neural Network (ANN)** modeli geliştirmek  
- MNIST veri seti üzerinde:
  - model eğitimi  
  - loss ve optimizer kullanımı  
  - forward / backward propagation  
  - GPU (CUDA) desteği  
  - test accuracy hesaplama  
  süreçlerini uygulamak
- Derin öğrenme projeleri için **temel bir referans yapı** oluşturmak

---

##  Kullanılan Veri Seti

**MNIST Handwritten Digits Dataset**

- 60.000 eğitim görüntüsü  
- 10.000 test görüntüsü  
- Görüntüler: **28×28**, tek kanal (grayscale)  
- Sınıflar: **0–9** arası rakamlar

---

##  Model Mimarisi (ANN)

Model tamamen **fully connected (dense)** katmanlardan oluşmaktadır:

- **Input:** 28×28 = 784 nöron  
- **Hidden Layer 1:** 128 nöron + ReLU  
- **Hidden Layer 2:** 64 nöron  
- **Output Layer:** 10 nöron (0–9 sınıfları)

Bu mimari, temel ANN yaklaşımını göstermek amacıyla tercih edilmiştir.

---

##  Eğitim Detayları

- **Loss Function:** CrossEntropyLoss  
- **Optimizer:** Adam (lr = 0.001)  
- **Batch Size:** 64  
- **Epoch:** 10  
- **Device:** CUDA (GPU) / CPU (otomatik seçim)

Eğitim sürecinde:
- Epoch başına ortalama loss hesaplanmış  
- Eğitim süreci **loss grafiği** ile izlenmiştir

---

##  Model Değerlendirme

- Model, eğitim sırasında kullanılmayan **test veri seti** üzerinde değerlendirilmiştir  
- Test accuracy hesaplanarak modelin **genelleme performansı** ölçülmüştür

---

##  Örnek Sonuçlar

- Eğitim sürecinde loss değerleri düzenli olarak azalmaktadır  
- Test accuracy MNIST veri seti için beklenen seviyededir

---

##  Proje Yapısı

- `get_data_loaders` → Veri yükleme ve preprocessing  
- `NeuralNetwork` → ANN model tanımı  
- `train_model` → Eğitim döngüsü  
- `test_model` → Test ve accuracy hesaplama  
- `visualize_samples` → MNIST örnek görselleştirme

Kod yapısı **modüler ve okunabilir** olacak şekilde tasarlanmıştır.

---

##  Kullanılan Teknolojiler

- Python  
- PyTorch  
- Torchvision  
- Matplotlib
