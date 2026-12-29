# CNN Image Classification in PyTorch

Image classification on Fashion-MNIST with PyTorch, going from a simple MLP to a residual CNN.

> **Status: old project.** I made this around 2024 while learning CNNs in PyTorch. I cleaned up the code to publish it here, but I'm not actively working on it.

## Technologies

Python · PyTorch · torchvision · TorchMetrics · Matplotlib · mlxtend · Jupyter

## Summary

The notebook trains four models to classify 28x28 grayscale images of clothing into 10 classes, and compares them on the test set:

1. **Baseline:** an MLP with one hidden layer.
2. **CNN:** two convolutional blocks with max pooling and a linear classifier.
3. **Residual CNN:** a similar network with skip connections.
4. **Bigger residual CNN:** 32 channels instead of 10, trained for longer with data augmentation (flips and rotations).

## Results

| Model                                         | Epochs | Test loss  | Test accuracy |
| --------------------------------------------- | :----: | :--------: | :-----------: |
| Baseline (MLP)                                |   3    |   0.4933   |    82.69%     |
| CNN                                           |   3    |   0.3369   |    87.87%     |
| Residual CNN                                  |   3    |   0.3350   |    87.60%     |
| **Residual CNN (32 channels + augmentation)** |   5    | **0.2778** |  **90.22%**   |

- Convolutions give the clearest gain over the baseline, about 5 points of accuracy.
- Skip connections make no real difference here, as the network is very shallow.
- The last model is the best one, but it changes capacity, augmentation and epochs at once, so the gain can't be attributed to just one of them.

Each model was trained once with a fixed seed, so small differences are not meaningful. Results may vary slightly on other hardware.

## Repository layout

```
cnn.ipynb            notebook with the experiments and results
fashion_mnist/
  data.py            datasets, augmentation and dataloaders
  models.py          baseline, CNN and residual CNN
  engine.py          training, evaluation and prediction
  plots.py           sample images and confusion matrix
```

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook cnn.ipynb
```

The dataset is downloaded automatically the first time. It uses a GPU (CUDA or Apple Silicon) if there is one, and the CPU otherwise.
