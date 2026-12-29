import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy

def get_device() -> torch.device:
    """
    Pick the best available device: CUDA, Apple Silicon (MPS) or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    
    return torch.device("cpu")

def train_model(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
) -> list[float]:
    """
    Train a model and return the mean training loss of each epoch.
    """
    model.to(device)
    model.train()
    losses = []
    start = time.perf_counter()

    for epoch in range(epochs):
        total_loss = 0.0

        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            loss = loss_fn(model(X), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.detach()

        losses.append((total_loss / len(dataloader)).item())
        print(f"Epoch {epoch + 1}/{epochs} | Train loss: {losses[-1]:.4f}")

    print(f"Training time on {device}: {time.perf_counter() - start:.1f} seconds")
    return losses

def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    num_classes: int,
    device: torch.device,
) -> dict[str, float]:
    """
    Return the mean loss and the accuracy (0 to 1) of a model on a dataset.
    """
    accuracy = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
    model.to(device)
    model.eval()
    total_loss = 0.0

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += loss_fn(logits, y)
            accuracy.update(logits, y)

    results = {
        "loss": (total_loss / len(dataloader)).item(),
        "accuracy": accuracy.compute().item(),
    }
    print(f"Test loss: {results['loss']:.4f} | Test accuracy: {results['accuracy']:.2%}")
    return results

def predict(model: nn.Module, dataloader: DataLoader, device: torch.device) -> torch.Tensor:
    """
    Return the predicted class of every example, in dataloader order.
    """
    model.to(device)
    model.eval()

    with torch.inference_mode():
        return torch.cat([model(X.to(device)).argmax(dim=1).cpu() for X, _ in dataloader])