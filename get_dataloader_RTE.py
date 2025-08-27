import os
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch import device
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from collections import defaultdict
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np


class ThyroidDataset(Dataset):
    def __init__(self, root_dir, split, transform=None,folder_number=0):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.patient_ids = []

        # 选择 folder
        folder_name = f'folder{0}'
        type_path = os.path.join(root_dir, '2D',folder_name)

        for label in ['0', '1','2']:
            dataset_path = os.path.join(type_path, label, split)
            print(dataset_path)
            for patient_folder in os.listdir(dataset_path):
                patient_folder_path = os.path.join(dataset_path, patient_folder)
                for image_name in os.listdir(patient_folder_path):
                    image_path = os.path.join(patient_folder_path, image_name)
                    self.image_paths.append(image_path)
                    self.labels.append(int(label))
                    self.patient_ids.append(patient_folder)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = datasets.folder.default_loader(self.image_paths[idx])
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        patient_id = self.patient_ids[idx]
        image_path=self.image_paths
        return image, label, patient_id,image_path


# 定义获取数据加载器的函数
def get_dataloaders(root_dir, batch_size=32, folder_number=0):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5)
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5)
    ])

    train_dataset = ThyroidDataset(root_dir, 'train', train_transform, folder_number)
#    val_dataset = ThyroidDataset(root_dir, 'val', test_transform, folder_number)
    test_dataset = ThyroidDataset(root_dir, 'test', test_transform, folder_number)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    #val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader,test_loader

