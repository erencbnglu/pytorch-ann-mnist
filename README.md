# El Yazısı Rakam Tanıma

El yazısı rakamları tanıyan yapay sinir ağı. Veri hazırlama, eğitim ve test adımlarının tamamı PyTorch ile yazıldı.

## Model

| Katman | Yapı |
| :-- | :-- |
| Giriş | 28×28 piksel, 784 nöron |
| 1. gizli katman | 128 nöron, ReLU |
| 2. gizli katman | 64 nöron |
| Çıkış | 10 rakam |

## Eğitim

- **Veri:** MNIST, 60.000 eğitim ve 10.000 test görüntüsü
- **Optimizasyon:** Adam (öğrenme oranı 0,001), CrossEntropyLoss, 64'lük gruplar, 10 epoch
- **Donanım:** CUDA desteği, uygun GPU yoksa CPU ile çalışır
- **Değerlendirme:** Doğruluk, modelin eğitimde görmediği test verisiyle ölçülür
- **Kod yapısı:** Veri hazırlama, model, eğitim ve test birbirinden bağımsız işlevlerdir

## Kurulum

```bash
pip install -r requirements.txt
python main.py
```

## Teknolojiler

`Python` `PyTorch` `Torchvision` `Matplotlib`
