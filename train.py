from random import shuffle

import get_dataloader_2D
# from matplotlib import pyplot as plt
import torch
import torchvision
import copy
from torch import nn
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from torchvision import transforms
from sklearn.metrics import confusion_matrix
import numpy as np
import torch.optim as optim

import torch
import torchvision.models as models
from  get_dataloader_2D import *

class SoftmaxLoss(nn.Module):
    def __init__(self):
        super(SoftmaxLoss, self).__init__()
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.nll_loss = nn.NLLLoss()

    def forward(self, outputs, labels):
        log_probs = self.log_softmax(outputs)
        loss = self.nll_loss(log_probs, labels)
        return loss

def get_mean_and_std(train_data):
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=True)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    for X, _ in train_loader:
        for d in range(3):
            mean[d] += X[:, d, :, :].mean()
            std[d] += X[:, d, :, :].std()
    mean.div_(len(train_data))
    std.div_(len(train_data))
    return list(mean.numpy()), list(std.numpy())

mode = 'singleMode_2Dneck_resnet50_early'

model = models.resnet50(pretrained=True)

# 获取原始全连接层的输入特征数
num_ftrs = model.fc.in_features

# 修改全连接层，使其输出 3 类
model.fc = nn.Linear(num_ftrs, 3)
criterion = SoftmaxLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
lr = 0.001

BATCHSIZE = 32
root=r'D:\DGprovince\single_data\2D\folder_0\侧颈二分类'
train_dl, val_dl, test_dl =get_dataloader_2D.get_dataloaders(root)

def train(dl, model, loss_fn, optimizer):
    size = len(dl.dataset)
    num_batches = len(dl)

    train_loss, correct = 0, 0
    model.train()
    for x, y,z,w, in dl:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            train_loss += loss.item()
    correct /= size
    train_loss /= num_batches
    return correct, train_loss

def test(test_dl, model, loss_fn):
    size = len(test_dl.dataset)
    num_batches = len(test_dl)

    test_loss, correct = 0, 0
    model.eval()
    with torch.no_grad():
        for x, y,z,w, in test_dl:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            test_loss += loss.item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        correct /= size
        test_loss /= num_batches
        return correct, test_loss

device = torch.device("cuda")
model = model.to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

epochs = 100
patience = 15  # 早停的耐心值
best_val = 0
best_acc = 0
patience_counter = 0

train_loss = []
train_acc = []
val_loss = []
val_acc = []
test_loss = []
test_acc = []

PATH = r"D:\DGprovince\single_data\2D\folder_0\侧颈二分类\{}_model.pth".format(mode)

for epoch in range(epochs):
    epoch_acc, epoch_loss = train(train_dl, model, loss_fn, optimizer)
    epoch_val_acc, epoch_val_loss = test(val_dl, model, loss_fn)
    epoch_test_acc, epoch_test_loss = test(test_dl, model, loss_fn)

    if epoch_val_acc > best_val:
        best_model_wts = copy.deepcopy(model.state_dict())
        best_val = epoch_val_acc
        best_acc = epoch_test_acc
        torch.save(model, PATH)
        patience_counter = 0  # 重新计数
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print("Early stopping triggered!")
        break

    train_acc.append(epoch_acc)
    train_loss.append(epoch_loss)
    val_acc.append(epoch_val_acc)
    val_loss.append(epoch_val_loss)
    test_acc.append(epoch_test_acc)
    test_loss.append(epoch_test_loss)

    template = ("epoch:{:2d},train_loss:{:.5f},train_acc:{:.1f},val_loss:{:.5f},val_acc:{:.1f},test_loss:{:.5f},test_acc:{:.1f},best_acc:{:.1f},:{:.5f}")
    print(template.format(epoch + 1, epoch_loss, epoch_acc * 100, epoch_val_loss , epoch_val_acc * 100 ,epoch_test_loss, epoch_test_acc * 100, best_acc * 100, optimizer.param_groups[0]['lr']))

print("Done")

plt.plot(train_loss, label='Train loss')
plt.plot(val_loss, label='val loss')
plt.plot(test_loss, label='Test loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss Curve')
plt.show()

plt.plot(train_acc, label='Train acc')
plt.plot(val_acc, label='Val acc')
plt.plot(test_acc, label='Test acc')
plt.xlabel('Epochs')
plt.ylabel('ACC')
plt.legend()
plt.title('ACC Curve')
plt.show()

model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for x, y,z,w, in test_dl:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        all_preds.extend(pred.argmax(1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())

conf_matrix = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()

plt.xlabel('Predicted Label')
plt.ylabel('True Label')

thresh = conf_matrix.max() / 2.
for i in range(conf_matrix.shape[0]):
    for j in range(conf_matrix.shape[1]):
        plt.text(j, i, format(conf_matrix[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if conf_matrix[i, j] > thresh else "black")

plt.tight_layout()
plt.show()


