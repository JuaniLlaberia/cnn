import matplotlib.pyplot as plt
import torch
from mlxtend.plotting import plot_confusion_matrix as mlxtend_confusion_matrix
from torchmetrics.classification import MulticlassConfusionMatrix

def plot_samples(dataset, rows: int = 2, cols: int = 5):
    """
    Plot the first images of a dataset with their class names.
    """
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.2))
    for i, ax in enumerate(axes.flat):
        image, label = dataset[i]
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(dataset.classes[label])
        ax.axis("off")
    fig.tight_layout()
    return fig

def plot_confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, class_names: list[str]):
    """
    Plot the confusion matrix of a set of predictions.
    """
    matrix = MulticlassConfusionMatrix(num_classes=len(class_names))(preds, targets)
    fig, _ = mlxtend_confusion_matrix(
        conf_mat=matrix.numpy(), class_names=class_names, figsize=(10, 7)
    )
    return fig