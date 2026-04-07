# -*- coding: utf-8 -*-
"""
Training script for Model M2 (reuses ModelM1 architecture) on CIFAR-10 and CIFAR-100.
200 epochs, logs accuracy and loss each epoch, saves best checkpoint and plots.

Usage:
    # Train on CIFAR-10
    python train_M2_cifar.py --dataset cifar10

    # Train on CIFAR-100
    python train_M2_cifar.py --dataset cifar100

    # Evaluate best model
    python train_M2_cifar.py --dataset cifar10 --evaluate
"""

import os
import sys
import time
import shutil
import argparse

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.modelM1 import ModelM1
from models.cross_entropy import LabelSmoothingCrossEntropy
import writeLogAcc as wA

# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(description='Train M2 on CIFAR-10 / CIFAR-100')
parser.add_argument('--dataset',  type=str, default='cifar10', choices=['cifar10', 'cifar100'])
parser.add_argument('--data',     type=str, default='../../dataML', help='path to dataset root')
parser.add_argument('--epochs',   type=int, default=200)
parser.add_argument('--batch',    type=int, default=128)
parser.add_argument('--lr',       type=float, default=0.1)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--wd',       type=float, default=1e-4)
parser.add_argument('--schedule', nargs='+', type=int, default=[100, 150, 180],
                    help='epochs to drop LR by 0.1')
parser.add_argument('--workers',  type=int, default=4)
parser.add_argument('--evaluate', action='store_true', help='evaluate best saved model')
parser.add_argument('--resume',   type=str, default='', help='path to checkpoint')


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


def accuracy(output, target):
    with torch.no_grad():
        _, pred = output.max(1)
        return pred.eq(target).sum().item() / target.size(0) * 100.0


def save_checkpoint(state, is_best, directory):
    path = os.path.join(directory, 'checkpoint.pth.tar')
    torch.save(state, path)
    if is_best:
        shutil.copyfile(path, os.path.join(directory, 'model_best.pth.tar'))


def save_plot(train_vals, val_vals, ylabel, title, filepath):
    epochs = list(range(1, len(train_vals) + 1))
    plt.figure()
    plt.plot(epochs, train_vals, label='Train')
    plt.plot(epochs, val_vals,   label='Val')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def get_loaders(dataset, data_root, batch_size, workers):
    normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                     std=[0.2023, 0.1994, 0.2010])
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    cls = datasets.CIFAR10 if dataset == 'cifar10' else datasets.CIFAR100
    train_set = cls(root=data_root, train=True,  download=True, transform=train_tf)
    val_set   = cls(root=data_root, train=False, download=True, transform=val_tf)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True)

    n_class = 10 if dataset == 'cifar10' else 100
    return train_loader, val_loader, n_class


# --------------------------------------------------------------------------- #
# Train / Validate
# --------------------------------------------------------------------------- #
def train_one_epoch(loader, model, criterion, optimizer, epoch, device):
    model.train()
    losses = AverageMeter()
    accs   = AverageMeter()

    for i, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), imgs.size(0))
        accs.update(accuracy(out, labels), imgs.size(0))

        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            print(f'  [train] epoch {epoch}  step [{i+1}/{len(loader)}]  '
                  f'loss={losses.avg:.4f}  acc={accs.avg:.2f}%')

    return losses.avg, accs.avg


def validate(loader, model, criterion, device):
    model.eval()
    losses = AverageMeter()
    accs   = AverageMeter()

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            losses.update(loss.item(), imgs.size(0))
            accs.update(accuracy(out, labels), imgs.size(0))

    print(f'  [val]   loss={losses.avg:.4f}  acc={accs.avg:.2f}%')
    return losses.avg, accs.avg


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parser.parse_args()

    arch     = f'M2_{args.dataset}'
    save_dir = f'./checkpoints/{arch}/'
    log_file = os.path.join(save_dir, f'{arch}.txt')
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_loader, val_loader, n_class = get_loaders(
        args.dataset, args.data, args.batch, args.workers)
    print(f'Dataset: {args.dataset.upper()}  |  Classes: {n_class}')

    model = ModelM1(n_class=n_class).to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    train_criterion = LabelSmoothingCrossEntropy(smoothing=0.1).to(device)
    val_criterion   = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.schedule, gamma=0.1)

    # Evaluate mode
    if args.evaluate:
        ckpt_path = os.path.join(save_dir, 'model_best.pth.tar')
        if not os.path.isfile(ckpt_path):
            print(f'No checkpoint at {ckpt_path}')
            return
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        vl_loss, vl_acc = validate(val_loader, model, val_criterion, device)
        print(f'Best model => loss={vl_loss:.4f}  acc={vl_acc:.2f}%')
        return

    # Resume
    start_epoch = 0
    best_acc    = 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        start_epoch = ckpt['epoch']
        best_acc    = ckpt['best_acc']
        model.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        print(f'Resumed from epoch {start_epoch}')

    cudnn.benchmark = True

    train_loss_hist, train_acc_hist = [], []
    val_loss_hist,   val_acc_hist   = [], []

    for epoch in range(start_epoch, args.epochs):
        t0     = time.time()
        cur_lr = optimizer.param_groups[0]['lr']
        print(f'\nEpoch {epoch+1}/{args.epochs}  lr={cur_lr:.6f}')

        tr_loss, tr_acc = train_one_epoch(train_loader, model, train_criterion, optimizer, epoch+1, device)
        vl_loss, vl_acc = validate(val_loader, model, val_criterion, device)

        scheduler.step()

        train_loss_hist.append(tr_loss);  train_acc_hist.append(tr_acc)
        val_loss_hist.append(vl_loss);    val_acc_hist.append(vl_acc)

        is_best  = vl_acc > best_acc
        best_acc = max(vl_acc, best_acc)
        save_checkpoint({'epoch': epoch+1, 'state_dict': model.state_dict(),
                         'best_acc': best_acc, 'optimizer': optimizer.state_dict()},
                        is_best, save_dir)

        elapsed = time.time() - t0
        line = (f'Epoch {epoch+1}/{args.epochs}  '
                f'loss_train={tr_loss:.4f}  acc_train={tr_acc:.2f}%  '
                f'loss_val={vl_loss:.4f}  acc_val={vl_acc:.2f}%  '
                f'best={best_acc:.2f}%  time={elapsed:.1f}s')
        print(line)
        wA.writeLogAcc(log_file, line)

        save_plot(train_loss_hist, val_loss_hist, 'Loss',
                  f'M2 {args.dataset.upper()} Loss',
                  os.path.join(save_dir, 'loss.png'))
        save_plot(train_acc_hist, val_acc_hist, 'Accuracy (%)',
                  f'M2 {args.dataset.upper()} Accuracy',
                  os.path.join(save_dir, 'accuracy.png'))

    print(f'\nDone. Best val acc: {best_acc:.2f}%')
    print(f'Logs and plots saved to: {save_dir}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped')
        sys.exit(0)
