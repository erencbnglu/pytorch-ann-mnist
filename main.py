import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.optim as optim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data_loaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def visualize_samples(loader, n):
    images, labels = next(iter(loader))
    
    fig, axes = plt.subplots(1, n, figsize=(10, 5))
    print(images[0].shape)

    for i in range(n):
        

        ax = axes[i]
        img = images[i].squeeze().numpy()

        ax.imshow(img, cmap='gray')
        ax.set_title(f'Label: {labels[i].item()}')
        ax.axis('off')
    plt.show()


class NeuralNetwork(nn.Module):

    def __init__(self):

        super(NeuralNetwork, self).__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.fc3(x)

        return x
    

def define_loss_and_optimizer(model):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    return criterion, optimizer


def train_model(model: nn.Module, train_loader, criterion: nn.Module, optimizer: optim.Optimizer, epochs = 10):
    model.train() # Modeli eğitim moduna almak
    train_losses = [] # Her epoch için loss değerlerini listede tutmak

    for epoch in range(epochs): # Tüm eğitim verisini epoch sayısı kadar dolaşmak
        total_loss = 0 # Epoch boyunca her batchde ki lossların toplamını tutmak için, epoch bitince ortalama loss hesaplamak için kullanılcak

        for images, labels in train_loader: # Modeli tüm veriye parça parça (batch batch) öğretmek
            images, labels = images.to(device), labels.to(device) # Verinin GPU üzerine taşınması için
            optimizer.zero_grad() # Bir önce ki batchdan kalan gradientleri temizlemek için 
            predictions = model(images) # Görüntüleri modele sokup modelin ürettiği tahmin skorlarını alır
            loss = criterion(predictions, labels) # Tahmin ile gerçek değer arasında ki farkı sayıya döker
            loss.backward() # Modelin hatasını alır ve bu hatanın tüm ağırlıklara nasıl dağıtılacağını hesaplar.
            optimizer.step() # Hataların azaltılması için ağırlıkları günceller 

            total_loss = total_loss + loss.item() # Epoch için batch loss'larını toplar (izleme amaçlı)

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch: {epoch+1}/{epochs}, Loss: {avg_loss:.3f} ")

    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses, marker = "o", linestyle = "-", label = "Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.show()

            
def test_model(model: nn.Module, test_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)
            _, predicted = torch.max(predictions, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Test Accuracy: {100 * correct / total:.3f}%')


if __name__ == "__main__":
    train_loader , test_loader = get_data_loaders()
    visualize_samples(train_loader, 5)
    model = NeuralNetwork().to(device)
    criterion, optimizer = define_loss_and_optimizer(model)
    train_model(model, train_loader, criterion, optimizer, epochs=10)
    test_model(model, test_loader)

