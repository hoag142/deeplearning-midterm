# -*- coding: utf-8 -*-
"""
Training script for Model M1 - 5-class animal classification
Supports both 224x224 and 32x32 image sizes.

Usage:
    # Train with 224x224 images (default)
    python train_M1.py --data ./dataset_animals --imgsize 224

    # Train with 32x32 images
    python train_M1.py --data ./dataset_animals --imgsize 32

    # Resume from checkpoint
    python train_M1.py --data ./dataset_animals --imgsize 224 --resume ./checkpoints/M1_224/checkpoint.pth.tar

    # Evaluate best model
    python train_M1.py --data ./dataset_animals --imgsize 224 --evaluate
"""

import os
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
import writeLogAcc as wA

# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(description='Train M1 on custom animal dataset')
parser.add_argument('--data',     type=str, default='./dataset_animals', help='path to dataset (must have train/ and val/ subfolders)')
parser.add_argument('--imgsize',  type=int, default=224, choices=[32, 224], help='input image size: 32 or 224')
parser.add_argument('--epochs',   type=int, default=100)
parser.add_argument('--batch',    type=int, default=32)
parser.add_argument('--lr',       type=float, default=0.01)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--wd',       type=float, default=1e-4)
parser.add_argument('--workers',  type=int, default=4)
parser.add_argument('--resume',   type=str, default='', help='path to checkpoint to resume from')
parser.add_argument('--evaluate', action='store_true', help='evaluate best saved model')
parser.add_argument('--nclass',   type=int, default=5, help='number of classes')


# --------------------------------------------------------------------------- #
# Helper classes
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
    """Top-1 accuracy."""
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.max(1)
        correct = pred.eq(target).sum().item()
        return correct / batch_size * 100.0


def adjust_lr(optimizer, epoch, base_lr):
    """Decay LR by 10x at epoch 30, 60, 80."""
    if epoch in [30, 60, 80]:
        for g in optimizer.param_groups:
            g['lr'] *= 0.1
    return optimizer.param_groups[0]['lr']


def save_checkpoint(state, is_best, directory):
    path = os.path.join(directory, 'checkpoint.pth.tar')
    torch.save(state, path)
    if is_best:
        shutil.copyfile(path, os.path.join(directory, 'model_best.pth.tar'))


def save_plot(train_vals, val_vals, ylabel, title, filepath):
    epochs = list(range(len(train_vals)))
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
# Data transforms
# --------------------------------------------------------------------------- #
def get_transforms(imgsize):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if imgsize == 224:
        train_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            normalize,
        ])
        val_tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
    else:  # 32x32
        train_tf = transforms.Compose([
            transforms.Resize((36, 36)),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            normalize,
        ])
        val_tf = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            normalize,
        ])
    return train_tf, val_tf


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

        acc = accuracy(out, labels)
        losses.update(loss.item(), imgs.size(0))
        accs.update(acc, imgs.size(0))

        if (i + 1) % 10 == 0 or (i + 1) == len(loader):
            print(f'  Epoch [{epoch}] step [{i+1}/{len(loader)}]  '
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
            acc  = accuracy(out, labels)
            losses.update(loss.item(), imgs.size(0))
            accs.update(acc, imgs.size(0))

    print(f'  [Val] loss={losses.avg:.4f}  acc={accs.avg:.2f}%')
    return losses.avg, accs.avg


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parser.parse_args()

    arch      = f'M1_{args.imgsize}'
    save_dir  = f'./checkpoints/{arch}/'
    log_file  = os.path.join(save_dir, f'{arch}.txt')
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Model
    model = ModelM1(n_class=args.nclass).to(device)
    print(model)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.wd)

    # Data
    train_tf, val_tf = get_transforms(args.imgsize)
    train_set = datasets.ImageFolder(os.path.join(args.data, 'train'), train_tf)
    val_set   = datasets.ImageFolder(os.path.join(args.data, 'val'),   val_tf)
    print(f'Classes: {train_set.classes}')
    print(f'Train samples: {len(train_set)}  |  Val samples: {len(val_set)}')

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # Evaluate mode
    if args.evaluate:
        ckpt_path = os.path.join(save_dir, 'model_best.pth.tar')
        if not os.path.isfile(ckpt_path):
            print(f'No checkpoint found at {ckpt_path}')
            return
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        val_loss, val_acc = validate(val_loader, model, criterion, device)
        print(f'Best model => loss={val_loss:.4f}  acc={val_acc:.2f}%')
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

    # History lists (for plotting)
    train_loss_hist, train_acc_hist = [], []
    val_loss_hist,   val_acc_hist   = [], []

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        t0  = time.time()
        cur_lr = adjust_lr(optimizer, epoch, args.lr)
        print(f'\nEpoch {epoch+1}/{args.epochs}  lr={cur_lr:.6f}')

        tr_loss, tr_acc = train_one_epoch(train_loader, model, criterion, optimizer, epoch+1, device)
        vl_loss, vl_acc = validate(val_loader, model, criterion, device)

        train_loss_hist.append(tr_loss);  train_acc_hist.append(tr_acc)
        val_loss_hist.append(vl_loss);    val_acc_hist.append(vl_acc)

        is_best = vl_acc > best_acc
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

        # Save plots every epoch
        save_plot(train_loss_hist, val_loss_hist, 'Loss',     f'M1 {args.imgsize}x{args.imgsize} Loss',     os.path.join(save_dir, 'loss.png'))
        save_plot(train_acc_hist,  val_acc_hist,  'Accuracy', f'M1 {args.imgsize}x{args.imgsize} Accuracy', os.path.join(save_dir, 'accuracy.png'))

    print(f'\nTraining done. Best val acc: {best_acc:.2f}%')
    print(f'Logs and plots saved to: {save_dir}')


if __name__ == '__main__':
    main()
