"""Shared validation and test inference."""

import torch


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    labels = []
    predictions = []

    with torch.no_grad():
        for images, batch_labels in loader:
            images, batch_labels = images.to(device), batch_labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, batch_labels).item() * images.size(0)
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())

    if not labels:
        raise ValueError("Cannot evaluate an empty dataset")

    return {
        "loss": total_loss / len(labels),
        "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
        "labels": labels,
        "predictions": predictions,
    }
