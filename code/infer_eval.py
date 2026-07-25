# -*- coding: utf-8 -*-
"""
用训练好的 U^2-Net 模型对测试集推理并评测。
  1. 前向得到显著图 d0，归一化到 [0,1]，缩放回 GT 原尺寸
  2. 用 py_sod_metrics 计算 MAE / maxF / meanF / weighted-F / S-measure / E-measure
  3. 挑若干样本保存 "输入 | GT | 预测" 三联对比图（报告用）
  4. 可选保存全部预测显著图到 results/

用法示例：
  python infer_eval.py --model ../checkpoints/u2net/u2net_itr78000_loss0.606.pth \
                       --data_dir ../data/test/DUTS-TE --img_subdir DUTS-TE-Image \
                       --gt_subdir DUTS-TE-Mask --dataset DUTS-TE
"""
import os
import glob
import argparse

import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data_loader import RescaleT, ToTensorLab, SalObjDataset
from model import U2NET, U2NETP
from py_sod_metrics import MAE, Fmeasure, Smeasure, Emeasure, WeightedFmeasure

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)


def norm_pred(d):
    ma, mi = d.max(), d.min()
    return (d - mi) / (ma - mi + 1e-8)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=os.path.join(PROJ_DIR, 'checkpoints', 'u2net', 'u2net_itr78000_loss0.606.pth'))
    p.add_argument('--arch', choices=['u2net', 'u2netp'], default='u2net')
    p.add_argument('--data_dir', default=os.path.join(PROJ_DIR, 'data', 'test', 'DUTS-TE'))
    p.add_argument('--img_subdir', default='DUTS-TE-Image')
    p.add_argument('--gt_subdir', default='DUTS-TE-Mask')
    p.add_argument('--dataset', default='DUTS-TE')
    p.add_argument('--save_all', action='store_true', help='保存全部预测显著图到 results/')
    p.add_argument('--n_vis', type=int, default=8, help='生成三联对比图的样本数')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    img_dir = os.path.join(args.data_dir, args.img_subdir)
    gt_dir = os.path.join(args.data_dir, args.gt_subdir)
    img_list = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    gt_list = [os.path.join(gt_dir, os.path.splitext(os.path.basename(p))[0] + '.png') for p in img_list]
    print(f'[{args.dataset}] 测试图片 {len(img_list)} 张，模型 {os.path.basename(args.model)}')

    net = U2NET(3, 1) if args.arch == 'u2net' else U2NETP(3, 1)
    net.load_state_dict(torch.load(args.model, map_location=device))
    net.to(device).eval()

    dataset = SalObjDataset(img_list, gt_list,
                            transform=transforms.Compose([RescaleT(320), ToTensorLab(flag=0)]))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    FM, WFM, SM, EM, M = Fmeasure(), WeightedFmeasure(), Smeasure(), Emeasure(), MAE()

    out_dir = os.path.join(PROJ_DIR, 'results', args.dataset)
    if args.save_all:
        os.makedirs(out_dir, exist_ok=True)

    # 均匀挑选 n_vis 个样本做可视化
    vis_idx = set(np.linspace(0, len(img_list) - 1, args.n_vis).astype(int).tolist())
    vis_data = []

    with torch.no_grad():
        for i, data in enumerate(loader):
            img = data['image'].float().to(device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                d0 = net(img)[0]
            pred = norm_pred(d0[:, 0, :, :]).float().squeeze().cpu().numpy()  # 320x320, [0,1]

            gt = cv2.imread(gt_list[i], cv2.IMREAD_GRAYSCALE)
            H, W = gt.shape
            pred_full = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
            pred_u8 = (pred_full * 255).astype(np.uint8)

            FM.step(pred=pred_u8, gt=gt)
            WFM.step(pred=pred_u8, gt=gt)
            SM.step(pred=pred_u8, gt=gt)
            EM.step(pred=pred_u8, gt=gt)
            M.step(pred=pred_u8, gt=gt)

            if args.save_all:
                cv2.imwrite(os.path.join(out_dir, os.path.splitext(os.path.basename(img_list[i]))[0] + '.png'), pred_u8)
            if i in vis_idx:
                rgb = cv2.cvtColor(cv2.imread(img_list[i]), cv2.COLOR_BGR2RGB)
                vis_data.append((rgb, gt, pred_u8))

            if (i + 1) % 500 == 0:
                print(f'  已处理 {i + 1}/{len(img_list)}')

    fm = FM.get_results()['fm']
    em = EM.get_results()['em']
    res = {
        'maxF': float(fm['curve'].max()),
        'meanF': float(fm['curve'].mean()),
        'wFm': float(WFM.get_results()['wfm']),
        'S': float(SM.get_results()['sm']),
        'maxE': float(em['curve'].max()),
        'meanE': float(em['curve'].mean()),
        'MAE': float(M.get_results()['mae']),
    }
    print('\n==== 评测结果 [%s] ====' % args.dataset)
    for k, v in res.items():
        print(f'  {k:6s}: {v:.4f}')

    # 保存三联对比图
    rec_dir = os.path.join(PROJ_DIR, 'records', 'screenshots')
    os.makedirs(rec_dir, exist_ok=True)
    n = len(vis_data)
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.5 * n))
    if n == 1:
        axes = axes[None, :]
    col_titles = ['Input', 'Ground Truth', 'U^2-Net Prediction']
    for r, (rgb, gt, pred) in enumerate(vis_data):
        for c, im in enumerate([rgb, gt, pred]):
            ax = axes[r, c]
            ax.imshow(im, cmap=None if c == 0 else 'gray')
            ax.axis('off')
            if r == 0:
                ax.set_title(col_titles[c], fontsize=12)
    plt.tight_layout()
    vis_out = os.path.join(rec_dir, f'compare_{args.dataset}.png')
    plt.savefig(vis_out, dpi=150, bbox_inches='tight')
    print('三联对比图已保存:', vis_out)

    # 保存指标到 txt
    metr_out = os.path.join(PROJ_DIR, 'records', f'metrics_{args.dataset}.txt')
    with open(metr_out, 'w', encoding='utf-8') as f:
        f.write(f'Dataset: {args.dataset}  Model: {os.path.basename(args.model)}\n')
        for k, v in res.items():
            f.write(f'{k}: {v:.4f}\n')
    print('指标已保存:', metr_out)


if __name__ == '__main__':
    main()
