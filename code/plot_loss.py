# -*- coding: utf-8 -*-
"""
从训练产生的 loss CSV 画 loss 下降曲线（复现记录用）。
用法： python plot_loss.py ../logs/loss_u2net_YYYYmmdd_HHMMSS.csv
不传参则自动取 logs 下最新的 loss_*.csv。
输出 PNG 到 records/loss_curves/。
"""
import os
import sys
import glob
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)


def main():
    if len(sys.argv) > 1:
        csv_files = sys.argv[1:]
    else:
        csv_files = sorted(glob.glob(os.path.join(PROJ_DIR, 'logs', 'loss_*.csv')))
        if not csv_files:
            print('logs 下没有 loss_*.csv，先训练一会儿再来画。')
            return
    print('合并以下 CSV：')
    for c in csv_files:
        print('  -', os.path.basename(c))

    # 合并多段（如中途崩溃后续训会产生多段），按 iter 去重排序，得到完整单调曲线
    merged = {}
    for c in csv_files:
        with open(c, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                merged[int(row['iter'])] = (float(row['total_loss']), float(row['tar_loss']))
    it = sorted(merged)
    total = [merged[k][0] for k in it]
    tar = [merged[k][1] for k in it]
    print(f'合并后共 {len(it)} 个记录点，iter 范围 {it[0]}~{it[-1]}')

    plt.figure(figsize=(8, 5))
    plt.plot(it, total, label='Total loss (7 side outputs)', linewidth=1.5)
    plt.plot(it, tar, label='Target loss (d0)', linewidth=1.5)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('U^2-Net Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_dir = os.path.join(PROJ_DIR, 'records', 'loss_curves')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'loss_curve_full.png')
    plt.savefig(out, dpi=150)
    print('已保存曲线:', out)


if __name__ == '__main__':
    main()
