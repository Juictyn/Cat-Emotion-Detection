import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torchvision
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

datadir = "./CatEmotions/"

# set parameters

image_size = 224
batch_size = 8
num_epochs = 30
learning_rate = 5e-4

random_state = 42

torch.manual_seed(random_state)
np.random.seed(random_state)

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(
    root=os.path.join(datadir, "train"),
    transform=transform
)

valid_dataset = datasets.ImageFolder(
    root=os.path.join(datadir, "valid"),
    transform=transform
)


# check dataset information

class_names = train_dataset.classes
num_classes = len(class_names)

assert train_dataset.class_to_idx == valid_dataset.class_to_idx

print("Classes:", class_names)
print("Number of classes:", num_classes)
print("Class mapping:", train_dataset.class_to_idx)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))

train_counts = np.bincount(
    train_dataset.targets,
    minlength=num_classes
)

valid_counts = np.bincount(
    valid_dataset.targets,
    minlength=num_classes
)

distribution = pd.DataFrame({
    "Train": train_counts,
    "Validation": valid_counts
}, index=class_names)

distribution["Total"] = (
    distribution["Train"] + distribution["Validation"]
)

print(distribution)

# fig, axes = plt.subplots(
#     1, num_classes,
#     figsize=(3 * num_classes, 3),
#     squeeze=False
# )

# for i, class_name in enumerate(class_names):

#     idx = train_dataset.targets.index(i)

#     image_path, label = train_dataset.samples[idx]

#     image = train_dataset.loader(image_path)

#     axes[0, i].imshow(image)
#     axes[0, i].set_title(class_name)
#     axes[0, i].axis("off")

# plt.tight_layout()
# plt.show()

# load data

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

images, labels = next(iter(train_loader))

print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Labels:", labels)


# build training model (ViT)

model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)

# Freeze pretrained parameters
for param in model.parameters():
    param.requires_grad = False

# Replace classification head
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    num_classes
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.heads.parameters(),
    lr=learning_rate
)

print(model.heads)

# training and validation

train_loss_history = []
train_acc_history = []
valid_loss_history = []
valid_acc_history = []

best_valid_acc = -1.0

for epoch in range(num_epochs):

    # Training
    model.eval()
    model.heads.train()

    train_loss = 0.0
    train_correct = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        train_correct += (predictions == labels).sum().item()

    train_loss /= len(train_dataset)
    train_acc = train_correct / len(train_dataset)

    # Validation
    model.eval()

    valid_loss = 0.0
    valid_correct = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            valid_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            valid_correct += (predictions == labels).sum().item()

    valid_loss /= len(valid_dataset)
    valid_acc = valid_correct / len(valid_dataset)

    # Record training history
    train_loss_history.append(train_loss)
    train_acc_history.append(train_acc)

    valid_loss_history.append(valid_loss)
    valid_acc_history.append(valid_acc)

    # Save the best model
    if valid_acc > best_valid_acc:

        best_valid_acc = valid_acc

        torch.save(
            model.state_dict(),
            "vit_baseline.pth"
        )

    print(
        f"Epoch [{epoch+1:02d}/{num_epochs}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.2%} | "
        f"Valid Loss: {valid_loss:.4f} | "
        f"Valid Acc: {valid_acc:.2%}"
    )

print(f"\nBest Validation Accuracy: {best_valid_acc:.2%}")

# plot training history

epochs = np.arange(1, num_epochs + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Loss
axes[0].plot(epochs, train_loss_history, label="Training")
axes[0].plot(epochs, valid_loss_history, label="Validation")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_title("Training and Validation Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Accuracy
axes[1].plot(epochs, train_acc_history, label="Training")
axes[1].plot(epochs, valid_acc_history, label="Validation")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Training and Validation Accuracy")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("vit_baseline_training.png", dpi=300)
plt.show()

# evaluate the best model

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

model.load_state_dict(
    torch.load("vit_baseline.pth", map_location=device)
)

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in valid_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

print("Validation Accuracy:",
      accuracy_score(all_labels, all_predictions))

print("Balanced Accuracy:",
      balanced_accuracy_score(all_labels, all_predictions))

print("Macro F1-score:",
      f1_score(
          all_labels,
          all_predictions,
          labels=np.arange(num_classes),
          average="macro",
          zero_division=0
      ))

print("\nClassification Report:")

print(classification_report(
    all_labels,
    all_predictions,
    labels=np.arange(num_classes),
    target_names=class_names,
    zero_division=0
))

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=np.arange(num_classes)
)

class_acc = np.divide(
    cm.diagonal(),
    cm.sum(axis=1),
    out=np.full(num_classes, np.nan),
    where=cm.sum(axis=1) != 0
)

print("Per-class Accuracy:")

for class_name, acc in zip(class_names, class_acc):

    print(f"{class_name:12s}: {acc:.2%}")
    
fig, ax = plt.subplots(figsize=(8, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("ViT Baseline Confusion Matrix")
plt.tight_layout()
plt.savefig("vit_baseline_confusion_matrix.png", dpi=300)
plt.show()