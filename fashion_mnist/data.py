from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_augmentation() -> transforms.Compose:
    """
    Random horizontal flips and small rotations, for training only.
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
    ])

def get_dataset(train: bool, transform=None, root: str = "data") -> datasets.FashionMNIST:
    """
    Load a Fashion-MNIST split, downloading it the first time.
    """
    return datasets.FashionMNIST(
        root=root,
        train=train,
        download=True,
        transform=transform or transforms.ToTensor(),
    )

def get_dataloader(dataset, batch_size: int = 32, shuffle: bool = False) -> DataLoader:
    """
    Wrap a dataset in a DataLoader.
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)