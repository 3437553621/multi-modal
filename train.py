import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
import argparse
import datetime

from dataset.make_data_loader import make_data_loader
from utils.meter import AverageMeter
from utils.utils import setup_logger,rand_bbox

from models.multi_resnet18 import MultiModalNet
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
beta_alpha = 1.0
cutmix_prob = 0.5


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
#  训练
def train(args):
    set_seed(2025)
    output_file = args.output_file
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger("mmc", output_file, if_train=True)
    if output_file and not os.path.exists(output_file):
        os.makedirs(output_file)

    # data
    train_loader, val_loader = make_data_loader(args)
    # 模型
    model = MultiModalNet(num_classes=args.num_classes)
    model.to(device)

    # Mixup 策略下通常减小或关闭 Label Smoothing，这里暂时保持 0.0 或微小值
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_acc = 0

    print(f"Logging to {output_file}")
    logger.info(f"Dataset: {args.root}")
    logger.info(f"Num epochs: {args.epochs}, Batch size: {args.batch}, LR: {args.lr}")
    logger.info(f"Device: {device}\n")
    start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(f"\n\n========== Training Started: {start_time} ==========\n")

    loss_meter = AverageMeter()
    val_loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    val_acc_meter = AverageMeter()

    for epoch in range(args.epochs):
        loss_meter.reset()
        val_loss_meter.reset()
        acc_meter.reset()
        val_acc_meter.reset()

        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        # 策略：前 80% 的 Epochs 开启增强，最后 20 个 Epoch 关闭增强进行 Refinement
        enable_aug = True
        if epoch >= args.epochs - 20:
            enable_aug = False

        for x_c, x_d, x_ir, labels in pbar:
            x_c, x_d, x_ir, labels = x_c.to(device), x_d.to(device), x_ir.to(device), labels.to(device)

            optimizer.zero_grad()

            # --- CutMix / Mixup 逻辑开始 ---
            if enable_aug:
                r = np.random.rand(1)

                # 1. 生成 mixing ratio (lambda)
                lam = np.random.beta(beta_alpha, beta_alpha)

                # 2. 生成打乱的索引
                rand_index = torch.randperm(x_c.size(0)).to(device)

                # 准备标签对
                target_a = labels
                target_b = labels[rand_index]

                # 判断使用 CutMix 还是 Mixup
                if r < cutmix_prob:
                    # ----------------- CutMix -----------------
                    bbx1, bby1, bbx2, bby2 = rand_bbox(x_c.size(), lam)

                    # 重新计算 lambda
                    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x_c.size()[-1] * x_c.size()[-2]))

                    # 三模态同步执行
                    x_c[:, :, bbx1:bbx2, bby1:bby2] = x_c[rand_index, :, bbx1:bbx2, bby1:bby2]
                    x_d[:, :, bbx1:bbx2, bby1:bby2] = x_d[rand_index, :, bbx1:bbx2, bby1:bby2]
                    x_ir[:, :, bbx1:bbx2, bby1:bby2] = x_ir[rand_index, :, bbx1:bbx2, bby1:bby2]
                else:
                    # ----------------- Mixup -----------------
                    x_c = lam * x_c + (1 - lam) * x_c[rand_index]
                    x_d = lam * x_d + (1 - lam) * x_d[rand_index]
                    x_ir = lam * x_ir + (1 - lam) * x_ir[rand_index]

                # 3. 前向传播
                outputs = model(x_c, x_d, x_ir)

                # 4. 计算加权 Loss
                loss = lam * criterion(outputs, target_a) + (1 - lam) * criterion(outputs, target_b)

            else:
                # --- 关闭增强 (Refinement Stage) ---
                outputs = model(x_c, x_d, x_ir)
                loss = criterion(outputs, labels)
            # --- 逻辑结束 ---

            loss.backward()
            optimizer.step()

            loss_meter.update(loss.item(), x_c.shape[0])

            # 简单计算准确率 (注意：在Mixup阶段这个准确率参考意义有限)
            acc = (outputs.max(1)[1] == labels).float().mean()
            acc_meter.update(acc, 1)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc * 100:.2f}%", aug=f"{'On' if enable_aug else 'Off'}")

        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Epoch {epoch + 1} LR: {current_lr:.6f}")

        avg_loss = loss_meter.avg
        avg_acc = acc_meter.avg
        logger.info(f"Epoch [{epoch + 1}/{args.epochs}] Train Loss: {avg_loss:.4f} Train Acc: {avg_acc * 100:.2f}%")

        if epoch % args.eval_period == 0:
            model.eval()
            with torch.no_grad():
                for x_c, x_d, x_ir, labels in val_loader:
                    x_c, x_d, x_ir, labels = x_c.to(device), x_d.to(device), x_ir.to(device), labels.to(device)
                    outputs = model(x_c, x_d, x_ir)
                    val_loss = criterion(outputs, labels)
                    val_loss_meter.update(val_loss.item(), x_c.shape[0])

                    val_acc = (outputs.max(1)[1] == labels).float().mean()
                    val_acc_meter.update(val_acc, 1)

        logger.info(
            f"Epoch [{epoch + 1}/{args.epochs}] Val Loss {val_loss_meter.avg:.4f} Val Acc {val_acc_meter.avg:.4f}")

        # 保存最优模型
        if val_acc_meter.avg > best_acc:
            best_acc = val_acc_meter.avg
            save_path = os.path.join(args.output_file, "best_model.pth")
            torch.save({'state_dict': model.state_dict()}, save_path)
            logger.info(f"New best model saved ({best_acc * 100:.2f}%)")

    logger.info(f"\ntraining finished. Best val Acc: {best_acc * 100:.2f}%")
    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(f"\n========== Training Ended: {end_time} ==========\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a multi-modal ResNet18 classifier")
    parser.add_argument('--root', type=str, default='MMC/train_2k',
                        help='Training dataset root path')
    parser.add_argument('--train_labels', type=str, default='new_train_labels.txt', help='Label file name')
    parser.add_argument('--val_labels', type=str, default='val_labels.txt', help='Label file name')
    parser.add_argument('--epochs', type=int, default=80, help='Number of epochs')
    parser.add_argument('--eval_period', type=int, default=1, help='val per 1 epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_classes', type=int, default=13, help='Number of classes')
    parser.add_argument('--output_file', type=str, default='checkpoints/run1', help='Save checkpoint path')
    parser.add_argument('--workers', type=int, default=2, help='Number of DataLoader workers')
    parser.add_argument('--no_pretrain', action='store_true', help='Disable pretrained weights')
    args = parser.parse_args()
    train(args)
