# -*- coding: utf-8 -*-
"""
U^2-Net 复现训练脚本（适配 RTX 4060 Laptop 8GB）
在官方 u2net_train.py 基础上改造，主要改动：
  1. 用 argparse 管理超参，路径指向本项目 data 目录
  2. logging 同时输出到控制台和 logs/train_*.log（复现记录：训练日志）
  3. 接入 TensorBoard + CSV，自动记录 loss（复现记录：loss 下降曲线）
  4. 开启混合精度 AMP（省显存 / 提速），BCELoss 在 float32 下计算
  5. batch_size 降到可在 8GB 上跑；支持 checkpoint 断点续训
  6. Windows 下用 __main__ 保护 DataLoader 多进程
"""
import os
import csv
import glob
import time
import logging
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_loader import RescaleT, RandomCrop, ToTensorLab, SalObjDataset
from model import U2NET, U2NETP

# ------- 项目根目录（code 的上一级） --------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)

# ------- 损失函数（7 个 side output 的深监督 BCE） --------
bce_loss = nn.BCELoss(reduction='mean')  # 官方用已弃用的 size_average=True，这里改为等价的 reduction='mean'


def muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v):
    loss0 = bce_loss(d0, labels_v)
    loss1 = bce_loss(d1, labels_v)
    loss2 = bce_loss(d2, labels_v)
    loss3 = bce_loss(d3, labels_v)
    loss4 = bce_loss(d4, labels_v)
    loss5 = bce_loss(d5, labels_v)
    loss6 = bce_loss(d6, labels_v)
    loss = loss0 + loss1 + loss2 + loss3 + loss4 + loss5 + loss6
    return loss0, loss


def build_logger(log_path):
    logger = logging.getLogger("u2net")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['u2net', 'u2netp'], default='u2net')
    p.add_argument('--data_dir', default=os.path.join(PROJ_DIR, 'data', 'DUTS-TR'))
    p.add_argument('--img_subdir', default='DUTS-TR-Image')
    p.add_argument('--lbl_subdir', default='DUTS-TR-Mask')
    p.add_argument('--img_ext', default='.jpg')
    p.add_argument('--lbl_ext', default='.png')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch_size', type=int, default=8, help='4060 8GB：实测 batch6 用约4.9G/batch8 约6.4G，OOM 就调小')
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', action='store_true', default=True, help='混合精度，默认开')
    p.add_argument('--no_amp', dest='amp', action='store_false')
    p.add_argument('--save_frq', type=int, default=2000, help='每多少 iter 存一次模型')
    p.add_argument('--log_frq', type=int, default=10, help='每多少 iter 记一次 loss')
    p.add_argument('--resume', default='', help='续训的 checkpoint 路径(.ckpt)')
    return p.parse_args()


def main():
    args = parse_args()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    log_dir = os.path.join(PROJ_DIR, 'logs')
    ckpt_dir = os.path.join(PROJ_DIR, 'checkpoints', args.model)
    tb_dir = os.path.join(log_dir, 'tb', f'{args.model}_{stamp}')
    for d in (log_dir, ckpt_dir, tb_dir):
        os.makedirs(d, exist_ok=True)

    logger = build_logger(os.path.join(log_dir, f'train_{args.model}_{stamp}.log'))
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(tb_dir)
    csv_path = os.path.join(log_dir, f'loss_{args.model}_{stamp}.csv')
    csv_f = open(csv_path, 'w', newline='', encoding='utf-8')
    csv_w = csv.writer(csv_f)
    csv_w.writerow(['iter', 'epoch', 'total_loss', 'tar_loss', 'lr'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"设备: {device} | 模型: {args.model} | batch: {args.batch_size} | AMP: {args.amp}")

    # ------- 数据 --------
    img_dir = os.path.join(args.data_dir, args.img_subdir)
    lbl_dir = os.path.join(args.data_dir, args.lbl_subdir)
    tra_img_list = sorted(glob.glob(os.path.join(img_dir, '*' + args.img_ext)))
    tra_lbl_list = [os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0] + args.lbl_ext)
                    for p in tra_img_list]
    logger.info(f"训练图片: {len(tra_img_list)} 张，标签: {len(tra_lbl_list)} 张")
    if len(tra_img_list) == 0:
        logger.error(f"没找到图片，检查路径: {img_dir}")
        return
    missing = [p for p in tra_lbl_list if not os.path.exists(p)]
    if missing:
        logger.warning(f"有 {len(missing)} 个标签缺失，示例: {missing[:3]}")

    dataset = SalObjDataset(
        img_name_list=tra_img_list,
        lbl_name_list=tra_lbl_list,
        transform=transforms.Compose([RescaleT(320), RandomCrop(288), ToTensorLab(flag=0)]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0)

    # ------- 模型 / 优化器 / AMP --------
    net = U2NET(3, 1) if args.model == 'u2net' else U2NETP(3, 1)
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    # 用 bfloat16 做 AMP：其指数范围与 fp32 相同，不会像 float16 那样溢出成 NaN
    # （float16 曾在 epoch 9 触发 BCELoss 的 input in [0,1] 断言崩溃，见 records/bug_log.md #4）
    # bfloat16 不需要 loss scaling，故 GradScaler 关闭。
    amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=False)

    start_epoch, ite_num = 0, 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        net.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        try:
            scaler.load_state_dict(ckpt['scaler'])  # 切到 bf16 后 scaler 已停用，旧状态忽略即可
        except Exception:
            pass
        start_epoch = ckpt['epoch']
        ite_num = ckpt['ite_num']
        logger.info(f"从 {args.resume} 续训: epoch={start_epoch}, ite={ite_num}")

    # ------- 训练循环 --------
    logger.info("开始训练 ...")
    running_loss, running_tar, ite4val = 0.0, 0.0, 0
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        net.train()
        for i, data in enumerate(loader):
            ite_num += 1
            ite4val += 1
            inputs = data['image'].float().to(device, non_blocking=True)
            labels = data['label'].float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=args.amp):
                d0, d1, d2, d3, d4, d5, d6 = net(inputs)
            # BCELoss 在 autocast 下不安全，退出 autocast、转 float32 再算损失
            loss2, loss = muti_bce_loss_fusion(
                d0.float(), d1.float(), d2.float(), d3.float(),
                d4.float(), d5.float(), d6.float(), labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            running_tar += loss2.item()
            del d0, d1, d2, d3, d4, d5, d6, loss2, loss

            if ite_num % args.log_frq == 0:
                avg = running_loss / ite4val
                avg_tar = running_tar / ite4val
                speed = ite4val * args.batch_size / (time.time() - t0 + 1e-9)
                logger.info(f"[epoch {epoch+1}/{args.epochs}] ite {ite_num} | "
                            f"loss {avg:.4f} | tar {avg_tar:.4f} | {speed:.1f} img/s")
                writer.add_scalar('loss/total', avg, ite_num)
                writer.add_scalar('loss/tar', avg_tar, ite_num)
                csv_w.writerow([ite_num, epoch + 1, f'{avg:.6f}', f'{avg_tar:.6f}', args.lr])
                csv_f.flush()

            if ite_num % args.save_frq == 0:
                avg = running_loss / ite4val
                avg_tar = running_tar / ite4val
                # 用于评测的纯权重
                pth = os.path.join(ckpt_dir, f'{args.model}_itr{ite_num}_loss{avg:.3f}.pth')
                torch.save(net.state_dict(), pth)
                # 用于续训的完整 checkpoint
                torch.save({'model': net.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scaler': scaler.state_dict(), 'epoch': epoch, 'ite_num': ite_num},
                           os.path.join(ckpt_dir, 'last.ckpt'))
                logger.info(f"已保存: {os.path.basename(pth)} (+ last.ckpt)")
                running_loss, running_tar, ite4val = 0.0, 0.0, 0
                t0 = time.time()
                net.train()

    writer.close()
    csv_f.close()
    logger.info("训练结束。")


if __name__ == '__main__':
    main()
