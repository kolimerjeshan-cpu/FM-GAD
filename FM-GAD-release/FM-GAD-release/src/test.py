import argparse
import logging
import os
import pprint
from copy import deepcopy
import numpy as np
import cv2

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

from dataset.semi import SemiDataset
from model.semseg.dpt_distill_with_models_fuse_lbx import DPT
from util.utils import count_params, AverageMeter, intersectionAndUnion, init_log

def hrc_color_map():
    cmap = np.zeros((3, 3), dtype=np.uint8)
    cmap[0] = np.array([30, 60, 160])   # 0背景：深蓝色
    cmap[1] = np.array([255, 220, 0])   # 1云：亮黄色，对比强烈
    cmap[2] = np.array([255, 0, 0])
    return cmap
def save_separate(img, pred, label, save_dir, img_name):
    cmap = hrc_color_map()
    # 创建三级保存目录
    os.makedirs(os.path.join(save_dir, 'img'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'pred'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'label'), exist_ok=True)

    # 1. 保存原图（逆归一化 BGR存cv2）
    img = img.cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img * std + mean) * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(save_dir, 'img', img_name), img[:, :, ::-1])

    # 2. 保存预测分割图
    pred = pred.cpu().numpy().astype(np.uint8)
    pred_color = cmap[pred]
    cv2.imwrite(os.path.join(save_dir, 'pred', img_name), pred_color[:, :, ::-1])

    # 3. 保存标签图（255忽略类映射为黑色）
    label = label.cpu().numpy().astype(np.uint8)
    label[label == 255] = 0
    label_color = cmap[label]
    cv2.imwrite(os.path.join(save_dir, 'label', img_name), label_color[:, :, ::-1])

# ============================================================

def _strip_module_prefix(state_dict):
    """去除多卡训练module.前缀"""
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
    return new_state

def pad_to_14x(x):
    """图像长宽补齐至14整数倍"""
    B, C, H, W = x.shape
    pad_h = (14 - H % 14) % 14
    pad_w = (14 - W % 14) % 14
    padding = (0, pad_w, 0, pad_h)
    return F.pad(x, padding, mode='constant', value=0)

def build_model_from_cfg(cfg, device, checkpoint_path):
    """根据配置构建模型 + 加载训练权重"""
    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    key = cfg['backbone'].split('_')[-1]
    model = DPT(**{**model_configs[key], 'nclass': cfg['nclass']})

    # 加载训练保存的best.pth
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = ckpt['model'] if 'model' in ckpt else ckpt
        sd = _strip_module_prefix(sd)
        model.load_state_dict(sd, strict=False)
        print(f"✅ 成功加载权重: {checkpoint_path}")

    model.to(device)
    model.eval()
    return model

# ====================== 带可视化的评估函数 ======================
@torch.no_grad()
def evaluate_with_vis(model, loader, mode, cfg, multiplier=14, save_dir='vis_results', model_path=None):
    model.eval()
    device = next(model.parameters()).device
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    pred_meter = AverageMeter()
    target_meter = AverageMeter()

    # 指标txt保存路径
    if model_path is not None:
        parts = model_path.strip(os.sep).split(os.sep)
        folder_name = parts[-2] if len(parts) >= 2 else "result"
        eval_save_dir = os.path.join('./eval', folder_name)
        os.makedirs(eval_save_dir, exist_ok=True)
        save_txt = os.path.join(eval_save_dir, f"{folder_name}_result.txt")
    else:
        save_txt = "./eval/result.txt"
        os.makedirs("./eval", exist_ok=True)

    for idx, (img, mask, _) in enumerate(tqdm(loader, desc="Evaluating & Saving Vis")):
        img = img.to(device)
        mask = mask.to(device)
        B, C, H, W = img.shape

        # 补齐14倍数尺寸
        img_padded = pad_to_14x(img)
        outputs = model(img_padded)
        pred = outputs[0] if isinstance(outputs, tuple) else outputs

        # 还原原图尺寸
        pred = F.interpolate(pred, size=(H, W), mode='bilinear', align_corners=False)
        pred_argmax = pred.argmax(dim=1)

        # 可视化保存（batch_size=1，取第0张）
        save_separate(
            img=img.squeeze(0).cpu(),
            pred=pred_argmax.squeeze(0).cpu(),
            label=mask.squeeze(0).cpu(),
            save_dir=save_dir,
            img_name=f"test_{idx:04d}.png"
        )
        if idx % 10 == 0:
            print(f"📸 已保存可视化 {idx}/{len(loader)}")

        # 指标计算
        mask[mask == 6] = 255
        if mode == 'sliding_window':
            grid = cfg['crop_size']
            b, _, h, w = img.shape
            final = torch.zeros(b, cfg['nclass'], h, w).cuda()
            row = 0
            while row < h:
                col = 0
                while col < w:
                    patch_pred = model(img[:, :, row: row + grid, col: col + grid])
                    final[:, :, row: row + grid, col: col + grid] += patch_pred.softmax(dim=1)
                    if col == w - grid:
                        break
                    col = min(col + int(grid * 2 / 3), w - grid)
                if row == h - grid:
                    break
                row = min(row + int(grid * 2 / 3), h - grid)
            pred_eval = final.argmax(dim=1)
        else:
            pred_eval = pred_argmax

        intersection, union, target = intersectionAndUnion(
            pred_eval.cpu().numpy(), mask.cpu().numpy(), cfg['nclass'], 255
        )
        pred_sum = np.bincount(pred_eval.cpu().numpy().reshape(-1), minlength=cfg['nclass'])
        intersection_meter.update(intersection)
        union_meter.update(union)
        pred_meter.update(pred_sum)
        target_meter.update(target)

    # 全局指标统计
    intersection = intersection_meter.sum
    union = union_meter.sum
    pred_sum = pred_meter.sum
    target_sum = target_meter.sum

    iou_class = intersection / (union + 1e-10)
    precision = intersection / (pred_sum + 1e-10)
    recall = intersection / (target_sum + 1e-10)
    f1_class = 2 * precision * recall / (precision + recall + 1e-10)

    valid_classes = [i for i in range(cfg['nclass']) if i != 6]
    iou_class_valid = iou_class[valid_classes]
    f1_class_valid = f1_class[valid_classes]
    pred_sum_valid = pred_sum[valid_classes]
    target_sum_valid = target_sum[valid_classes]

    mIoU = np.mean(iou_class_valid) * 100
    mF1 = np.mean(f1_class_valid) * 100
    total_pixels = np.sum(target_sum_valid)
    p0 = np.sum(intersection[valid_classes]) / (total_pixels + 1e-10)
    pe = np.sum(pred_sum_valid * target_sum_valid) / ((total_pixels ** 2) + 1e-10)
    kappa = (p0 - pe) / (1 - pe + 1e-10)

    # 控制台打印
    print(f"\n===== 测试集指标 =====")
    print(f"mIoU: {mIoU:.2f}%")
    print(f"mF1: {mF1:.2f}%")
    print(f"Kappa: {kappa:.4f}")
    print("Per-class IoU & F1 (excluding class 6):")
    for i in valid_classes:
        print(f"Class {i}: IoU = {iou_class[i] * 100:.2f}%, F1 = {f1_class[i] * 100:.2f}%")

    # 写入txt
    with open(save_txt, "w", encoding="utf-8") as f:
        if model_path is not None:
            f.write(f"Model path: {model_path}\n\n")
        f.write(f"mIoU: {mIoU:.2f}%\n")
        f.write(f"mF1: {mF1:.2f}%\n")
        f.write(f"Kappa: {kappa:.4f}\n\n")
        f.write("Per-class results (excluding class 6):\n")
        for i in valid_classes:
            f.write(f"Class {i}: IoU = {iou_class[i] * 100:.2f}%, F1 = {f1_class[i] * 100:.2f}%\n")

    return mIoU, mF1, kappa, iou_class, f1_class

# ============================================================
def main():
    parser = argparse.ArgumentParser(description='HRC Test & Visualization Script')
    parser.add_argument('--config',
                        default='configs/gf1.yaml',
                        type=str, help="yaml配置文件路径")
    parser.add_argument('--checkpoint',
                        default='best.pth',
                        type=str, help="训练权重best.pth路径")
    parser.add_argument('--multiplier', default=14, type=int)
    parser.add_argument('--device', default=None, type=str)
    parser.add_argument('--vis-dir', default='gf1_vis_results', type=str, help="可视化图片保存目录")
    parser.add_argument('--split-root', default=None, type=str,
                        help='directory containing test.txt (default: data_root/split)')
    args = parser.parse_args()

    # 加载配置 & 日志
    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    logger = init_log('test_hrc', logging.INFO)
    logger.info("=== 加载配置 ===")
    logger.info(pprint.pformat(cfg))

    # 设备
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    logger.info(f"使用设备: {device}")

    # 构建模型并加载权重
    model = build_model_from_cfg(cfg, device, args.checkpoint)
    logger.info(f"总参数量: {count_params(model) / 1e6:.2f}M")

    # 测试集dataloader batch_size=1方便可视化
    _split_root = args.split_root or os.path.join(cfg['data_root'], 'split')
    with open(os.path.join(_split_root, 'test.txt')) as _f:
        _test_ids = _f.read().splitlines()
    testset = SemiDataset(cfg['dataset'], cfg['data_root'], 'test', id_path=_test_ids)
    testloader = DataLoader(
        testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False
    )
    eval_mode = 'original'  # hrc不用滑动窗口

    # 执行评估+可视化保存
    mIoU, mF1, kappa, iou_class, f1_class = evaluate_with_vis(
        model=model,
        loader=testloader,
        mode=eval_mode,
        cfg=cfg,
        multiplier=args.multiplier,
        save_dir=args.vis_dir,
        model_path=args.checkpoint
    )
    logger.info(f"\n最终 mIoU = {mIoU:.2f}%")
    logger.info(f"可视化图片已保存至: {args.vis_dir}/img、pred、label")
    logger.info(f"指标txt保存至: ./eval/")

if __name__ == '__main__':
    main()