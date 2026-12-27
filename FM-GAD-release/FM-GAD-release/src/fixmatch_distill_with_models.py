import argparse
from copy import deepcopy
from datetime import datetime
import gc
import logging
import os
import shutil
from pathlib import Path
import pprint
import random
import numpy as np
import torch
from torch import nn
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml
from torch.cuda.amp import autocast

from dataset.semi import SemiDataset
# from model.semseg.dpt_distill_with_models_fuse import DPT
from model.semseg.dpt_distill_with_models_fuse_lbx import DPT
from supervised import evaluate
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, init_log, AverageMeter
from util.dist_helper import setup_distributed
from gsloss import *

parser = argparse.ArgumentParser(description='Reproduced FixMatch with an EMA Teacher for Semi-Supervised Semantic Segmentation')
parser.add_argument('--config',default='/home/lbx/research/lbx/lbx2_RS/configs/gf1.yaml', type=str)  # required=False
# parser.add_argument('--save-path',  default='/home/b760/research/lbx/RS-MTDF-master/save-RS/save_gf1/save1', type=str)
parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--weights', default='0', type=float,
                    help='ECFD 对比损失权重：0=关闭（默认，与之前实验结果一致），0.1=开启')
parser.add_argument('--weights_dis', default='1', type=float)
parser.add_argument('--loss-align', dest='loss_align', action='store_true',
                    help='对齐 UniMatch 的 loss 配比：loss_u_s 两分支取平均 + 总损失除以 2')
parser.add_argument('--lr', default=5e-6, type=float,
                    help='学习率（覆盖 config），也会写进 run 目录名')
parser.add_argument('--ratios', default='1_2,1_4,1_8,1_16', type=str,
                    help='标注比例列表，逗号或空格分隔，如 1_2,1_4,1_8,1_16（也接受 1/2 这种写法）')
parser.add_argument('--seeds', default='1,2,3', type=str,
                    help='随机种子列表，逗号或空格分隔，如 1,2,3')
parser.add_argument('--save-root', default='/home/lbx/research/lbx/lbx2_RS', type=str,
                    help='保存根目录；每个 run 的目录为 {save-root}/{run-prefix}_{比例}_lr5_{种子}')
parser.add_argument('--run-prefix', default='save_gf1_811', type=str,
                    help="run 目录名前缀，默认 save_hrc_811，例如 save_hrc_811_1-2_lr5_1")
parser.add_argument('--split-root', default=None, type=str,
                    help='划分文件根目录，内部按比例分子目录：1_2/1_4/1_8/1_16')
parser.add_argument('--fresh', action='store_true',
                    help='（已废弃，默认行为就是覆盖重跑；保留仅为兼容旧命令）')
parser.add_argument('--keep-old', dest='overwrite_old', action='store_false',
                    help='不覆盖旧结果：若 run 目录已存在则跳过（默认是删掉旧目录重跑）')
parser.set_defaults(overwrite_old=True)
parser.add_argument('--no-skip-done', dest='skip_done', action='store_false',
                    help='默认跳过已训练完成的 run（latest.pth 中 epoch 已达上限）；加此参数则强制重跑')
parser.add_argument('--expandable_segments', action='store_true',
                    help='启用 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，缓解显存碎片')
parser.add_argument('--cudnn_benchmark', action='store_true',
                    help='开启 cudnn.benchmark（默认关闭，避免 322x322 显存 OOM）')
# ===== 消融开关（默认全开 = 完整模型）=====
parser.add_argument('--no_mf', dest='use_mf', action='store_false',
                    help='关掉 MF（多阶段特征融合），只用最深一层特征')
parser.add_argument('--no_gat', dest='use_gat', action='store_false',
                    help='关掉 GAT，特征翻译器退回普通 MLP')
parser.add_argument('--no_td2', dest='use_td2', action='store_false',
                    help="关掉 TD2（蒸馏损失用 'mse'）")
parser.set_defaults(use_mf=True, use_gat=True, use_td2=True)
parser.add_argument('--gat-layernorm', dest='gat_layernorm', action='store_true',
                    help='A1：GAT 归一化层用 LayerNorm（默认 InstanceNorm1d）')
parser.add_argument('--gat-residual', dest='gat_residual', action='store_true',
                    help='A2：GAT 加残差连接')
parser.add_argument('--td2-normalize', dest='td2_normalize', action='store_true',
                    help='A3：TD2 的 MSE 项做尺度归一化（默认已开启）')
parser.add_argument('--no-td2-normalize', dest='td2_normalize', action='store_false',
                    help='关闭 A3（回到未归一化的 MSE）')
parser.set_defaults(td2_normalize=True)   # A3 默认开（消融证明有效）
parser.add_argument('--mf-spatial-attn', dest='mf_spatial_attn', action='store_true',
                    help='A5：MF 通道注意力去掉全局池化，保留空间信息（开 MF 时默认启用）')
parser.add_argument('--no-mf-spatial-attn', dest='mf_spatial_attn', action='store_false',
                    help='关闭 A5，MF 用原版全局池化通道注意力（用于对比）')
parser.set_defaults(mf_spatial_attn=None)   # None = 跟随 use_mf
parser.add_argument('--td2-mse-only', dest='td2_mse_only', action='store_true',
                    help='A：TD2 只用归一化 MSE 项（去掉余弦项）')
parser.add_argument('--td2-cos-only', dest='td2_cos_only', action='store_true',
                    help='B：TD2 只用余弦项（去掉 MSE 项）')
parser.add_argument('--gat-no-mlp', dest='gat_use_mlp', action='store_false',
                    help='消融：GAT 去掉 MLP（全局）分支，只保留 Conv1d 分支')
parser.add_argument('--gat-no-conv', dest='gat_use_conv', action='store_false',
                    help='消融：GAT 去掉 Conv1d（局部）分支，只保留 MLP 分支')
parser.add_argument('--gat-fixed-gate', dest='gat_fixed_gate', default=None, type=float,
                    help='消融：固定门控权重（MLP 分支权重，Conv 为 1-该值）；默认自适应门控')
parser.add_argument('--distill-only-clip', dest='distill_only_clip', action='store_true',
                    help='消融：蒸馏只用 CLIP 专家（需不加 --no_clip_expert），等价于换蒸馏目标为 CLIP')
parser.add_argument('--random-teacher', dest='random_teacher_feature', action='store_true',
                    help='消融：教师特征换成随机特征（无信息对照）')
parser.add_argument('--gat-single-branch', dest='gat_single_branch', action='store_true',
                    help='C：GAT 用单分支线性投影替代门控双分支')
parser.add_argument('--mf-layerwise', dest='mf_layerwise', action='store_true',
                    help='A7：MF 改用分层独立降维 + 跨层注意力融合')
parser.add_argument('--mf-residual', dest='mf_residual', action='store_true',
                    help='A6：MF 融合特征与最深层特征做残差（默认已开启）')
parser.add_argument('--no-mf-residual', dest='mf_residual', action='store_false',
                    help='关闭 A6（MF 不加残差）')
parser.set_defaults(mf_residual=True)   # A6 默认开（实测让 MF 从 -0.13 变 +0.07）
parser.add_argument('--mf-layer-weights', dest='mf_layer_weights', action='store_true',
                    help='MF 启用分层可学习权重（对 4 层特征加权后再融合）')
parser.add_argument('--no-repeat-label', action='store_true',
                    help='标注集不循环放大（默认循环到与无标注等长，无标注数据全用上）')
parser.add_argument('--no_clip_expert', action='store_true',
                    help='关闭 CLIP expert 分支')
parser.add_argument('--results_file', default='', type=str,
                    help='训练结束后追加写入结果的 txt 路径；留空则不写')
parser.add_argument('--test-id-path', default='', type=str,
                    help='测试集清单路径（每行 "图片 标签"）；留空则用 splits/<dataset>/test.txt')
parser.add_argument('--save-every-epoch', dest='save_every_epoch', action='store_true',
                    help='每个 epoch 都额外保存 checkpoint_epoch_XXX.pth（默认只存 latest/best）')
parser.add_argument('--save-period', default=5, type=int,
                    help='配合 --save-every-epoch：每隔几个 epoch 存一份（默认 5）')
parser.add_argument('--eval-every', default=2, type=int,
                    help='每多少轮在验证集上评估一次并据此选 best（默认 1；设 5 表示每 5 轮测一次）')
parser.add_argument('--no-eval-test-each-epoch', dest='eval_test_each_epoch', action='store_false',
                    help='关闭"每轮同时在测试集上评估"，只在训练结束后用 best 权重测一次 test')
# 默认改为：训练中只测 val（选 best），训练结束用 best 权重测一次 test
parser.set_defaults(eval_test_each_epoch=False)
def _read_ids(path, subset):
    """读清单：两列 "image/x/xxx.jpg label/x/xxx.png" 原样；只有小图名时补全成两列。"""
    out = []
    for line in open(path, encoding='utf-8').read().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and '/' in parts[0]:
            out.append(parts[0] + ' ' + parts[1])
        else:
            # 注意：GF1 文件名含点（如 E104.3_N12.9），不能直接 splitext，否则会被截断
            stem = parts[0]
            for _ext in ('.jpg', '.png', '.JPG', '.PNG'):
                if stem.endswith(_ext):
                    stem = stem[:-len(_ext)]
                    break
            out.append('image/%s/%s.jpg label/%s/%s.png' % (subset, stem, subset, stem))
    return out


def append_result(results_file, record):
    """把一条结果追加写入 txt（首次写入时加表头）。"""
    if not results_file:
        return
    results_file = os.path.abspath(results_file)
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    new_file = not os.path.exists(results_file) or os.path.getsize(results_file) == 0
    with open(results_file, 'a', encoding='utf-8') as f:
        if new_file:
            f.write('# dataset={}\tbackbone={}\tlabeled={}\n'.format(
                record['dataset'], record['backbone'], record['labeled_id_path']))
            f.write('# run\tbest_mIoU\tbest_epoch\tbest_mIoU_ema\tbest_epoch_ema\tepochs\tfinished_at\trun_dir\ttest_mIoU\ttest_epoch\ttest_mIoU_ema\ttest_epoch_ema\n')
        f.write('{run}\t{mIoU:.2f}\t{best_epoch}\t{mIoU_ema:.2f}\t{best_epoch_ema}\t{epochs}\t{finished_at}\t{run_dir}\t{test_mIoU:.2f}\t{test_epoch}\t{test_mIoU_ema:.2f}\t{test_epoch_ema}\n'
                .format(**record))


# def main():
#     args = parser.parse_args()
#
#     # 缓解显存碎片化导致的 OOM，必须早于任何 CUDA 初始化
#     if args.expandable_segments:
#         os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

def main():
    args = parser.parse_args()

    # 缓解显存碎片化导致的 OOM，必须早于任何 CUDA 初始化
    if args.expandable_segments:
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    # torch.set_default_dtype(torch.float32)
    # torch.set_default_tensor_type(torch.FloatTensor)

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    # 划分目录默认跟随配置文件里的数据集：{data_root}/split
    if args.split_root is None:
        args.split_root = os.path.join(cfg['data_root'], 'split')
    print('[INFO] data_root =', cfg['data_root'], '| split-root =', args.split_root)
    cfg['lr'] = args.lr          # 学习率以命令行 --lr 为准（默认 8e-6）

    # DINOv2 的 patch size 固定为 14，输入边长必须能被 14 整除，否则 patch_embed 会直接 assert 失败。
    # 合法示例：252 (14x18)、266 (14x19)、322 (14x23)。注意 256 不合法（256 % 14 == 4）。
    if cfg.get('crop_size') and int(cfg['crop_size']) % 14 != 0:
        raise SystemExit('[ERROR] config 的 crop_size={} 不能被 DINOv2 的 patch size 14 整除；'
                         '请改成 252 / 266 / 322 之类的值。'.format(cfg['crop_size']))

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        logger.info('本次运行网格: ratios=%s  seeds=%s\n', args.ratios, args.seeds)

    cudnn.enabled = True
    # 关掉 cudnn 自动调优：benchmark=True 会让 cudnn 选 workspace 更大的卷积算法，
    # 在 322x322、batch 8、x/s1/s2 三路前向同时驻留显存时容易 CUDA OOM。
    # 之前能跑通的 1/2、1/4 实验都是在 benchmark=False 下完成的。
    # if args.cudnn_benchmark:
    #     cudnn.benchmark = True
    # else:
    #     cudnn.benchmark = False
    #     cudnn.deterministic = False
    if args.cudnn_benchmark:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True   # 固定种子时打开确定性
    if rank == 0:
        free_b, total_b = torch.cuda.mem_get_info()
        logger.info('GPU 显存: 已用 {:.1f} GiB / 总 {:.1f} GiB（空闲 {:.1f} GiB）'.format(
            (total_b - free_b) / 2**30, total_b / 2**30, free_b / 2**30))
        logger.info('cudnn.benchmark={}  PYTORCH_CUDA_ALLOC_CONF={}\n'.format(
            cudnn.benchmark, os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '(未设置)')))

    # ---------------- 标注比例 × 随机种子 双层循环 ----------------
    ratios = _parse_list(args.ratios)
    # '1' / '1_1' / 'full' 表示全量标注（全部 train patch 都算标注）
    ratios = ['1_1' if r in ('1', '1_1', 'full') else r for r in ratios]
    seeds = [int(s) for s in _parse_list(args.seeds)]
    runs = [(r, s) for r in ratios for s in seeds]

    if rank == 0:
        logger.info('共 %d 个 run（比例 %d × 种子 %d）：%s\n',
                    len(runs), len(ratios), len(seeds),
                    [r for r in runs])

    for idx, (ratio, seed) in enumerate(runs, 1):
        ratio_tag = '1-1' if ratio == '1_1' else ratio.replace('/', '-').replace('_', '-')
        # 目录名按 6 位小数写死，保证是 0.000008 这种格式（%g 会写成 8e-06）
        run_dir = os.path.join(args.save_root,
                               '{}_{}_lr5_{}_{:.6f}'.format(args.run_prefix, ratio_tag, seed, args.lr))
        _rdir = os.path.join(args.split_root, ratio)
        if ratio == '1_1':
            # 全量：用 train 划分的全部图片做标注，无标注集也用同一批
            _all = sorted(p.stem for p in Path(os.path.join(cfg['data_root'], 'image', 'train')).glob('*.jpg'))
            os.makedirs(_rdir, exist_ok=True)
            Path(os.path.join(_rdir, 'label.txt')).write_text('\n'.join(_all) + '\n', encoding='utf-8')
            Path(os.path.join(_rdir, 'unlabel.txt')).write_text('\n'.join(_all) + '\n', encoding='utf-8')
        _lab = 'labeled.txt' if os.path.isfile(os.path.join(_rdir, 'labeled.txt')) else 'label.txt'
        _unl = 'unlabeled.txt' if os.path.isfile(os.path.join(_rdir, 'unlabeled.txt')) else 'unlabel.txt'
        labeled_path = os.path.join(_rdir, _lab)
        unlabeled_path = os.path.join(_rdir, _unl)

        for f in (labeled_path, unlabeled_path):
            if not os.path.isfile(f):
                raise SystemExit('[ERROR] 找不到划分文件: {}'.format(f))

        if rank == 0:
            logger.info('=' * 78)
            logger.info('[%d/%d] ratio=%s  seed=%d  ->  %s', idx, len(runs), ratio_tag, seed, run_dir)

        # ===== 覆盖模式：目录已存在就整体删除，保证每次都是干净的 run =====
        if args.overwrite_old and os.path.isdir(run_dir):
            if rank == 0:
                n_old = len(os.listdir(run_dir))
                logger.info('***** 覆盖旧结果：删除已有目录 %s（%d 个文件）*****', run_dir, n_old)
                shutil.rmtree(run_dir, ignore_errors=True)
            torch.distributed.barrier()
        if not args.overwrite_old:
            done_ck = _done_checkpoint(run_dir, cfg['epochs']) if args.skip_done else None
        else:
            done_ck = None      # 覆盖模式下不再跳过任何 run
        if done_ck is not None:
            run_name = os.path.basename(os.path.abspath(run_dir))
            if rank == 0:
                logger.info('***** 跳过：该 run 已完成（epoch=%d，best mIoU=%.2f）*****',
                            int(done_ck.get('epoch', -1)), float(done_ck.get('previous_best', 0.0)))
                # 若结果 txt 里还没有它，就补一条，保证汇总完整
                if args.results_file and not _result_recorded(args.results_file, run_name):
                    _t, _te, _te2 = _read_summary(run_dir)   # 没有 final_summary.txt 时为 nan
                    append_result(args.results_file, {
                        'run': run_name,
                        'mIoU': float(done_ck.get('previous_best', 0.0)),
                        'mIoU_ema': float(done_ck.get('previous_best_ema', 0.0)),
                        'best_epoch': int(done_ck.get('best_epoch', -1)),
                        'best_epoch_ema': int(done_ck.get('best_epoch_ema', -1)),
                        'epochs': cfg['epochs'],
                        'finished_at': 'skipped(already done)',
                        'run_dir': os.path.abspath(run_dir),
                        'dataset': cfg['dataset'],
                        'backbone': cfg['backbone'],
                        'labeled_id_path': labeled_path,
                        'test_mIoU': _t, 'test_epoch': _te,
                        'test_mIoU_ema': _te2, 'test_epoch_ema': _te,
                    })
                    logger.info('***** 已把该 run 的既有结果补录到 %s *****\n', args.results_file)
                else:
                    logger.info('')
            continue

        try:
            train_one(ratio_tag, seed, cfg, args, logger, rank, world_size,
                      run_dir, labeled_path, unlabeled_path)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if rank == 0:
        logger.info('=' * 78)
        logger.info('全部 %d 个 run 结束', len(runs))


def _append_epoch_log(run_dir, line):
    """每个 epoch 结束往 run_dir/epoch_metrics.txt 追加一行，方便直接看/画曲线。"""
    with open(os.path.join(run_dir, 'epoch_metrics.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _parse_list(text):
    """'1_2,1_4' / '1_2 1_4' / '1/2' 都能解析。"""
    items = text.replace(',', ' ').replace('/', '_').split()
    return [x for x in items if x]


def _done_checkpoint(run_dir, epochs):
    """latest.pth 里的 epoch 已达到 cfg['epochs']-1 就认为该 run 已完成，返回该 checkpoint。"""
    ckpt = os.path.join(run_dir, 'latest.pth')
    if not os.path.exists(ckpt):
        return None
    try:
        ck = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
        if int(ck.get('epoch', -1)) >= int(epochs) - 1:
            return ck
    except Exception:
        pass
    return None


def _read_summary(run_dir):
    """读 final_summary.txt，返回 (test_mIoU, val_best_epoch, test_mIoU_ema)；缺失时 nan。"""
    path = os.path.join(run_dir, 'final_summary.txt')
    val = {}
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            if '\t' in line:
                k, v = line.rstrip('\n').split('\t', 1)
                val[k] = v
    def _f(k):
        try:
            return float(val.get(k, 'nan'))
        except ValueError:
            return float('nan')
    try:
        epoch = int(float(val.get('val_best_epoch', '-1')))
    except ValueError:
        epoch = -1
    return _f('test_mIoU@best_val'), epoch, _f('test_mIoU_ema@best_val_ema')


def _result_recorded(results_file, run_name):
    """结果 txt 里是否已有这个 run 的记录，避免重复追加。"""
    if not results_file or not os.path.exists(results_file):
        return False
    with open(results_file, 'r', encoding='utf-8') as f:
        return any(line.split('\t')[0] == run_name for line in f if not line.startswith('#'))


def train_one(ratio_tag, seed, cfg, args, logger, rank, world_size,
              run_dir, labeled_path, unlabeled_path):
    """单个 run：固定种子 → 建模 → 训练 → 评估 → 写结果。"""
    set_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()   # 每个 run 重新统计峰值显存

    run_log = None
    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        # 每个 run 一份日志：崩溃/断线后也能单独查看
        run_log = logging.getLogger('run')
        run_log.setLevel(logging.INFO)
        run_log.propagate = False
        for h in list(run_log.handlers):
            run_log.removeHandler(h)
            h.close()
        fh = logging.FileHandler(os.path.join(run_dir, 'train.log'), mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter('[%(asctime)s][%(levelname)8s] %(message)s'))
        run_log.addHandler(fh)
        logger.addHandler(fh)
        logger.info('***** lr=%.1e  *****', cfg['lr'])
        logger.info('***** ratio=%s  seed=%d（每 rank 种子 %d）  ECFD权重=%.2f  save=%s *****\n',
                    ratio_tag, seed, seed + rank, args.weights or 0.0, run_dir)
        writer = SummaryWriter(run_dir)
    else:
        writer = None

    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass'],
                   'use_clip_expert': not args.no_clip_expert,
                   'use_mf': args.use_mf,
                   'use_gat': args.use_gat,
                   'mf_layer_weights': args.mf_layer_weights,
                   'gat_layernorm': args.gat_layernorm,
                   'gat_residual': args.gat_residual,
                   'td2_normalize': args.td2_normalize,
                   # A5 默认关闭（实测 -0.62，无效）；如需实验可显式 --mf-spatial-attn
                   'mf_spatial_attn': bool(args.mf_spatial_attn),
                   'mf_residual': bool(args.mf_residual and args.use_mf),
                   'mf_layerwise': bool(args.mf_layerwise and args.use_mf),
                   'td2_mode': ('mse' if args.td2_mse_only else
                                'cos' if args.td2_cos_only else 'hybrid'),
                   'gat_single_branch': bool(args.gat_single_branch),
                   'gat_use_mlp': bool(args.gat_use_mlp),
                   'gat_use_conv': bool(args.gat_use_conv),
                   'gat_fixed_gate': args.gat_fixed_gate,
                   'distill_only_clip': bool(args.distill_only_clip),
                   'random_teacher_feature': bool(args.random_teacher_feature),
                   'distill_loss_type': 'hybrid' if args.use_td2 else 'mse'})
    state_dict = torch.load(f'./pretrained/{cfg["backbone"]}.pth')
    model.backbone.load_state_dict(state_dict)

    if cfg['lock_backbone']:
        model.lock_backbone()
    optimizer = AdamW(
        [
            {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['lr']},
            {'params': [param for name, param in model.named_parameters() if 'backbone' not in name],
             'lr': cfg['lr'] * cfg['lr_multi']}
        ],
        lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.01
    )

    if rank == 0:
        logger.info('Total params: {:.1f}M'.format(count_params(model)))
        logger.info('Encoder params: {:.1f}M'.format(count_params(model.backbone)))
        logger.info('Decoder params: {:.1f}M\n'.format(count_params(model.head)))

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # model.cuda()
    model.cuda().float()

    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    if cfg['criterion']['name'] == 'CELoss':
        criterion_l = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        # criterion_l = ProbOhemCrossEntropy2d_gd(
        #     ignore_index=255,
        #     thresh=cfg['criterion']['kwargs'].get('thresh', 0.7),
        #     min_kept=cfg['criterion']['kwargs'].get('min_kept', 256),
        #     use_gaussian_weight=True,
        #     out_idx=[2],
        #     sigma=cfg.get('sigma', 3.0)
        # ).cuda(local_rank)
        criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    # elif cfg['criterion']['name'] == 'OHEM':
    #     # criterion_l = ProbOhemCrossEntropy2d_gd(
    #     #     ignore_index=255,
    #     #     thresh=cfg['criterion']['kwargs'].get('thresh', 0.7),
    #     #     min_kept=cfg['criterion']['kwargs'].get('min_kept', 256),
    #     #     use_gaussian_weight=True,
    #     #     out_idx=[1, 2],
    #     #     sigma=cfg.get('sigma', 3.0)
    #     # ).cuda(local_rank)
    #     criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    # elif cfg['criterion']['name'] == 'OHEM':
    #     # criterion_l = ProbOhemCrossEntropy2d_gd(
    #     #     ignore_index=255,
    #     #     thresh=cfg['criterion']['kwargs'].get('thresh', 0.7),
    #     #     min_kept=cfg['criterion']['kwargs'].get('min_kept', 256),
    #     #     use_gaussian_weight=True,
    #     #     out_idx=[1, 2],
    #     #     sigma=cfg.get('sigma', 3.0)
    #     # ).cuda(local_rank)
    #     criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    # elif cfg['criterion']['name'] == 'OHEM':
    #     # criterion_l = ProbOhemCrossEntropy2d_gd(
    #     #     ignore_index=255,
    #     #     thresh=cfg['criterion']['kwargs'].get('thresh', 0.7),
    #     #     min_kept=cfg['criterion']['kwargs'].get('min_kept', 256),
    #     #     use_gaussian_weight=True,
    #     #     out_idx=[1, 2],
    #     #     sigma=cfg.get('sigma', 3.0)
    #     # ).cuda(local_rank)
    #     criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda(local_rank)

    trainset_u = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_u', cfg['crop_size'],
        _read_ids(unlabeled_path, 'train')
    )
    # 标注集循环到与无标注集等长（FixMatch 标准做法）：
    # 每轮迭代数 = 无标注迭代数，无标注数据全部用上；加 --no-repeat-label 可关闭
    _nsample = None if args.no_repeat_label else len(trainset_u.ids)
    trainset_l = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'],
        _read_ids(labeled_path, 'train'), nsample=_nsample
    )
    valset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'val',
        id_path=_read_ids(os.path.join(args.split_root, 'val.txt'), 'val')
    )
    # test 清单同样从 split-root 读（原来不传 id_path → 走默认的 splits/hrc/test.txt，已不存在）
    testset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'test',
        id_path=_read_ids(args.test_id_path or os.path.join(args.split_root, 'test.txt'), 'test')
    )

    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l, shuffle=True)
    trainloader_l = DataLoader(
        trainset_l, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True,
        sampler=trainsampler_l, persistent_workers=True, prefetch_factor=4
    )

    trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u, shuffle=True)
    trainloader_u = DataLoader(
        trainset_u, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True,
        sampler=trainsampler_u, persistent_workers=True, prefetch_factor=4
    )

    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(
        valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )

    testsampler = torch.utils.data.distributed.DistributedSampler(testset)
    testloader = DataLoader(
        testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=testsampler
    )

    total_iters = len(trainloader_u) * cfg['epochs']
    previous_best, previous_best_ema = 0.0, 0.0
    best_epoch, best_epoch_ema = 0, 0
    epoch = -1
    # 验证集上最好的权重（内存里留一份，训练结束后直接测 test，不必重新读盘）
    best_state_model, best_state_ema = None, None

    checkpoint = None
    ckpt_path = os.path.join(run_dir, 'latest.pth')
    if os.path.exists(ckpt_path):
        try:
            checkpoint = torch.load(ckpt_path)
        except Exception as e:
            # 断点被写坏（磁盘写满 / 进程中途被杀）。不删除用户数据：
            # 把坏文件改名保留，然后本次从头训练。
            bad_path = '{}.corrupt-{}'.format(ckpt_path, datetime.now().strftime('%Y%m%d-%H%M%S'))
            os.replace(ckpt_path, bad_path)
            if rank == 0:
                logger.warning('无法读取断点文件（%s）', e)
                logger.warning('已把损坏文件改名保留为 %s，本次从头训练', bad_path)
            checkpoint = None

    if checkpoint is not None:
        # 同一 save_path 换数据集/类别数时会静默加载出错误的权重，这里明确拦下
        ck_ds, ck_nclass = checkpoint.get('dataset'), checkpoint.get('nclass')
        if (ck_ds is not None and ck_ds != cfg['dataset']) or \
           (ck_nclass is not None and ck_nclass != cfg['nclass']):
            raise SystemExit('[ERROR] 断点与当前配置不匹配：checkpoint 是 dataset={} nclass={}，'
                             '当前是 dataset={} nclass={}。\n'
                             '        save_path 里残留了别的实验的 checkpoint，请换 save-path 或删掉该目录下的 latest.pth。'
                             .format(ck_ds, ck_nclass, cfg['dataset'], cfg['nclass']))

        try:
            model.load_state_dict(checkpoint['model'])
            model_ema.load_state_dict(checkpoint['model_ema'])
        except RuntimeError as e:
            raise SystemExit('[ERROR] 断点权重与当前模型结构不匹配：{}\n'
                             '        请删除 "{}" 后从头训练。'.format(e, ckpt_path))
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        previous_best_ema = checkpoint['previous_best_ema']
        best_epoch = checkpoint['best_epoch']
        best_epoch_ema = checkpoint['best_epoch_ema']

        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    best_pth = os.path.join(run_dir, 'best.pth')
    if os.path.exists(best_pth):
        try:
            best_ck = torch.load(best_pth, map_location='cpu', weights_only=False)
            best_state_model = {k: v.cpu() for k, v in best_ck['model'].items()}
            best_state_ema = {k: v.cpu() for k, v in best_ck['model_ema'].items()}
        except Exception as e:
            logger.info('读取 best.pth 失败（%s），训练结束后将改用 latest.pth 测 test', e)

    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, Previous best: {:.2f} @epoch-{:}, '
                        'EMA: {:.2f} @epoch-{:}'.format(epoch, previous_best, best_epoch, previous_best_ema,
                                                        best_epoch_ema))

        total_loss = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_s = AverageMeter()
        total_distillation_loss = AverageMeter()
        total_contrastive_loss = AverageMeter()
        total_mask_ratio = AverageMeter()

        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)

        loader = zip(trainloader_l, trainloader_u)

        model.train()

        # for i, ((img_x, mask_x),
        #         (img_u_w, img_u_s, _, ignore_mask, cutmix_box, _)) in enumerate(loader):
        #
        #     img_x, mask_x = img_x.cuda(), mask_x.cuda()
        #     img_u_w, img_u_s = img_u_w.cuda(), img_u_s.cuda()
        #     ignore_mask, cutmix_box = ignore_mask.cuda(), cutmix_box.cuda()
        #
        #     with torch.no_grad():
        #         pred_u_w = model_ema(img_u_w).detach()
        #         conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
        #         mask_u_w = pred_u_w.argmax(dim=1)
        #
        #     img_u_s[cutmix_box.unsqueeze(1).expand(img_u_s.shape) == 1] = img_u_s.flip(0)[cutmix_box.unsqueeze(1).expand(img_u_s.shape) == 1]
        #
        #     num_lb, num_ulb = img_x.shape[0], img_u_s.shape[0]
        #     pred, dis_loss = model(torch.cat((img_x, img_u_s)), compute_loss=True)
        #     pred_x, pred_u_s = pred.split([num_lb, num_ulb])
        #     mask_u_w_cutmixed, conf_u_w_cutmixed, ignore_mask_cutmixed = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
        #
        #     mask_u_w_cutmixed[cutmix_box == 1] = mask_u_w.flip(0)[cutmix_box == 1]
        #     conf_u_w_cutmixed[cutmix_box == 1] = conf_u_w.flip(0)[cutmix_box == 1]
        #     ignore_mask_cutmixed[cutmix_box == 1] = ignore_mask.flip(0)[cutmix_box == 1]
        #
        #     loss_x = criterion_l(pred_x, mask_x)
        #
        #     loss_u_s = criterion_u(pred_u_s, mask_u_w_cutmixed)
        #     loss_u_s = loss_u_s * ((conf_u_w_cutmixed >= cfg['conf_thresh']) & (ignore_mask_cutmixed != 255))
        #     loss_u_s = loss_u_s.sum() / (ignore_mask_cutmixed != 255).sum().item()
        #
        #     loss = (loss_x + loss_u_s + dis_loss) / 3.0
        # #####gl
        # 双分支强扰动版本（带不同的cutmix策略）
        for i, ((img_x, mask_x),
                (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2)) in enumerate(loader):

            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w, img_u_s1, img_u_s2 = img_u_w.cuda(), img_u_s1.cuda(), img_u_s2.cuda()
            ignore_mask, cutmix_box1, cutmix_box2 = ignore_mask.cuda(), cutmix_box1.cuda(), cutmix_box2.cuda()

            with torch.no_grad():
                pred_u_w = model_ema(img_u_w).detach()
                conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                mask_u_w = pred_u_w.argmax(dim=1)

            # 对两个强扰动分支分别应用不同的cutmix
            img_u_s1[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1] = img_u_s1.flip(0)[
                cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1]
            img_u_s2[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1] = img_u_s2.flip(0)[
                cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1]

            num_lb, num_ulb = img_x.shape[0], img_u_s1.shape[0]

            # pred, dis_loss = model(torch.cat((img_x, img_u_s1, img_u_s2)), compute_loss=True)
            # pred_x, pred_u_s1, pred_u_s2 = pred.split([num_lb, num_ulb, num_ulb])

            # 分别前向传播，计算各自的dis_loss
            pred_x, dis_loss_x, contrastive_loss_x = model(img_x, compute_loss=True)
            pred_u_s1, dis_loss_u1, contrastive_loss_u1 = model(img_u_s1, compute_loss=True)
            pred_u_s2, dis_loss_u2, contrastive_loss_u2 = model(img_u_s2, compute_loss=True)
            dis_loss = (dis_loss_x + dis_loss_u1 + dis_loss_u2) / 3
            contrastive_loss = (contrastive_loss_x + contrastive_loss_u1 + contrastive_loss_u2) / 3

            # # 分别计算两个分支的dis_loss  跑不动
            # pred_x = model(img_x, compute_loss=False)
            # pred_combined1, dis_loss1 = model(torch.cat((img_x, img_u_s1)), compute_loss=True)
            # pred_combined2, dis_loss2 = model(torch.cat((img_x, img_u_s2)), compute_loss=True)
            # # 取两个分支dis_loss的平均值
            # dis_loss = (dis_loss1 + dis_loss2) / 2
            # 从拼接结果中分别提取pred_x, pred_u_s1, pred_u_s2
            # num_lb = img_x.shape[0]
            # pred_x1, pred_u_s1 = pred_combined1.split([num_lb, img_u_s1.shape[0]])
            # pred_x2, pred_u_s2 = pred_combined2.split([num_lb, img_u_s2.shape[0]])

            # 为两个分支准备伪标签（使用不同的cutmix）
            mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
            mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()

            # 第一个分支的cutmix
            mask_u_w_cutmixed1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
            conf_u_w_cutmixed1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
            ignore_mask_cutmixed1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]

            # 第二个分支的cutmix（使用不同的cutmix_box2）
            mask_u_w_cutmixed2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
            conf_u_w_cutmixed2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
            ignore_mask_cutmixed2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]

            # 有监督损失
            loss_x = criterion_l(pred_x, mask_x)

            # 第一个强扰动分支的无监督损失
            loss_u_s1 = criterion_u(pred_u_s1, mask_u_w_cutmixed1)
            loss_u_s1 = loss_u_s1 * ((conf_u_w_cutmixed1 >= cfg['conf_thresh']) & (ignore_mask_cutmixed1 != 255))
            loss_u_s1 = loss_u_s1.sum() / max((ignore_mask_cutmixed1 != 255).sum().item(), 1e-8)

            # 第二个强扰动分支的无监督损失
            loss_u_s2 = criterion_u(pred_u_s2, mask_u_w_cutmixed2)
            loss_u_s2 = loss_u_s2 * ((conf_u_w_cutmixed2 >= cfg['conf_thresh']) & (ignore_mask_cutmixed2 != 255))
            loss_u_s2 = loss_u_s2.sum() / max((ignore_mask_cutmixed2 != 255).sum().item(), 1e-8)

            # 加权组合两个分支的损失（可以给不同分支不同权重）
            weight1, weight2 = 1, 1  # 可调整
            if args.loss_align:
                # 对齐 UniMatch 的 loss 配比：两分支取平均
                loss_u_s = (loss_u_s1 + loss_u_s2) / 2.0
            else:
                loss_u_s = weight1 * loss_u_s1 + weight2 * loss_u_s2

            # 总损失
            weights_dis = args.weights_dis
            weight = args.weights
            if weight:
                contrastive_loss = contrastive_loss * weight
            else:
                # ECFD 关闭：对比损失不参与总损失
                contrastive_loss = contrastive_loss * 0
            dis_loss = weights_dis * dis_loss

            if args.loss_align:
                # 对齐 UniMatch：总损失除以 2
                loss = (loss_x + loss_u_s + dis_loss + contrastive_loss) / 2.0
            else:
                loss = loss_x + loss_u_s +  dis_loss + contrastive_loss
            # loss = loss_x + loss_u_s + 0.001 * dis_loss
            # print(weight)

            #     ############gl

            torch.distributed.barrier()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_s.update(loss_u_s.item())
            mask_ratio = ((conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)).sum().item() / (
                        ignore_mask != 255).sum()
            total_mask_ratio.update(mask_ratio.item())
            total_distillation_loss.update(dis_loss.item())
            total_contrastive_loss.update(contrastive_loss.item())
            iters = epoch * len(trainloader_u) + i
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']
            ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
            for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_s', loss_u_s.item(), iters)
                writer.add_scalar('train/dis_loss', dis_loss.item(), iters)
                writer.add_scalar('train/contrastive_loss', contrastive_loss.item(), iters)

                writer.add_scalar('train/mask_ratio', mask_ratio, iters)

            _n_iters = min(len(trainloader_l), len(trainloader_u))   # 实际每轮迭代数
            if (i % max(1, _n_iters // 8) == 0) and (rank == 0):
                logger.info(
                    'Iters: {:}, LR: {:.7f}, Total loss: {:.3f}, Loss x: {:.3f}, Loss s: {:.3f}, dis_loss:{:.3f}, contrastive_loss:{:.3f}, Mask ratio: '
                    '{:.3f}'.format(i, optimizer.param_groups[0]['lr'], total_loss.avg, total_loss_x.avg,
                                    total_loss_s.avg, total_distillation_loss.avg, total_contrastive_loss.avg,
                                    total_mask_ratio.avg))

        if rank == 0:
            logger.info('峰值显存 (epoch {}): {:.2f} GiB'.format(
                epoch, torch.cuda.max_memory_allocated() / 2**30))

        eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'
        # ---- 验证集：按 --eval-every 间隔测（默认每轮），据此选 best ----
        is_last = (epoch + 1) == cfg['epochs']
        do_val = (args.eval_every <= 1) or (((epoch + 1) % args.eval_every) == 0) or is_last
        test_mIoU, test_iou_class = float('nan'), []
        test_mIoU_ema, test_iou_class_ema = float('nan'), []
        if not do_val:
            # 跳过验证：不评估、不更新 best，也【不写 4.2 GB 的 latest.pth】（写盘是每轮主要开销）。
            # 只在验证轮 / 最后一轮落盘，因此跳过轮不具备断点续训能力，best 逻辑不受影响。
            if rank == 0:
                logger.info('***** epoch %d 跳过验证（每 %d 轮测一次），best 仍为 %.2f @epoch-%d（本轮不存盘）*****',
                            epoch, args.eval_every, previous_best, best_epoch)
            if (epoch + 1) == cfg['epochs']:
                pass        # 最后一轮沿用正常流程（会评估 + 保存）
            else:
                continue
        mIoU, iou_class = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
        mIoU_ema, iou_class_ema = evaluate(model_ema, valloader, eval_mode, cfg, multiplier=14)

        if args.eval_test_each_epoch:
            # ---- 测试集：每个 epoch 也测（只用于记录曲线，不参与选模型，避免测试集泄漏） ----
            test_mIoU, test_iou_class = evaluate(model, testloader, eval_mode, cfg, multiplier=14)
            test_mIoU_ema, test_iou_class_ema = evaluate(model_ema, testloader, eval_mode, cfg, multiplier=14)

        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation [val] ***** >>>> Class [{:} {:}] IoU: {:.2f}, '
                            'EMA: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou,
                                                 iou_class_ema[cls_idx]))
            logger.info(
                '***** Evaluation [val] {} ***** >>>> MeanIoU: {:.2f}, EMA: {:.2f}'.format(eval_mode, mIoU, mIoU_ema))
            if args.eval_test_each_epoch:
                for (cls_idx, iou) in enumerate(test_iou_class):
                    logger.info('***** Evaluation [test] ***** >>>> Class [{:} {:}] IoU: {:.2f}, '
                                'EMA: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou,
                                                     test_iou_class_ema[cls_idx]))
            logger.info('')

            # 每轮一行的汇总（便于直接 grep / 画曲线）
            _append_epoch_log(run_dir,
                              'epoch={} t={} val_mIoU={:.2f} val_mIoU_ema={:.2f} test_mIoU={} test_mIoU_ema={}'.format(
                                  epoch, datetime.now().strftime('%H:%M:%S'),
                                  mIoU, mIoU_ema,
                                  '{:.2f}'.format(test_mIoU) if args.eval_test_each_epoch else '-',
                                  '{:.2f}'.format(test_mIoU_ema) if args.eval_test_each_epoch else '-'))

            writer.add_scalar('eval/val_mIoU', mIoU, epoch)
            writer.add_scalar('eval/val_mIoU_ema', mIoU_ema, epoch)
            if args.eval_test_each_epoch:
                writer.add_scalar('eval/test_mIoU', test_mIoU, epoch)
                writer.add_scalar('eval/test_mIoU_ema', test_mIoU_ema, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/val_%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)
                writer.add_scalar('eval/val_%s_IoU_ema' % (CLASSES[cfg['dataset']][i]), iou_class_ema[i], epoch)
                if args.eval_test_each_epoch:
                    writer.add_scalar('eval/test_%s_IoU' % (CLASSES[cfg['dataset']][i]), test_iou_class[i], epoch)
                    writer.add_scalar('eval/test_%s_IoU_ema' % (CLASSES[cfg['dataset']][i]), test_iou_class_ema[i], epoch)

        is_best = mIoU >= previous_best

        previous_best = max(mIoU, previous_best)
        previous_best_ema = max(mIoU_ema, previous_best_ema)
        if mIoU == previous_best:
            best_epoch = epoch
            best_state_model = {k: v.cpu() for k, v in model.state_dict().items()}
            best_state_ema = {k: v.cpu() for k, v in model_ema.state_dict().items()}
        if mIoU_ema == previous_best_ema:
            best_epoch_ema = epoch

        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'model_ema': model_ema.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
                'previous_best_ema': previous_best_ema,
                'best_epoch': best_epoch,
                'best_epoch_ema': best_epoch_ema,
                'dataset': cfg['dataset'],
                'nclass': cfg['nclass'],
                'backbone': cfg['backbone'],
            }
            # 只保留 best：验证集创新高时才写 best.pth，并把它当作 latest.pth（供"是否已完成"判断）。
            # 中间轮不落盘，省磁盘（每个 run 只占一份权重）。
            if is_best:
                torch.save(checkpoint, os.path.join(run_dir, 'best.pth'))
            # 最后一轮无条件写一份，保证完成后能判定 done；若不是 best，best.pth 仍是最优权重
            #if epoch + 1 == cfg['epochs'] or is_best:
                #torch.save(checkpoint, os.path.join(run_dir, 'latest.pth'))
            #if args.save_every_epoch and (epoch + 1) % max(1, args.save_period) == 0:
                #torch.save(checkpoint, os.path.join(run_dir, 'checkpoint_epoch_{:03d}.pth'.format(epoch)))

    torch.distributed.barrier()   # 等 rank0 写完 best.pth，其他 rank 再决定是否读盘

    # 训练结束后：用验证集选出来的 best 权重跑一次完整测试集，作为该 run 的 test 指标
    eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'
    test_mIoU_best, test_mIoU_ema_best = float('nan'), float('nan')
    test_iou_best, test_iou_ema_best = [], []
    model_state, ema_state = best_state_model, best_state_ema
    if model_state is None:      # 没有在内存里留下 best（例如没有断点又是0轮），退回 latest.pth
        ck = os.path.join(run_dir, 'latest.pth')
        if os.path.exists(ck):
            _ck = torch.load(ck, map_location='cpu', weights_only=False)
            model_state, ema_state = _ck.get('model'), _ck.get('model_ema')
    if model_state is not None:
        model.load_state_dict(model_state, strict=False)
        model.eval()
        test_mIoU_best, test_iou_best = evaluate(model, testloader, eval_mode, cfg, multiplier=14)
        if ema_state is not None:
            model_ema.load_state_dict(ema_state, strict=False)
            model_ema.eval()
            test_mIoU_ema_best, test_iou_ema_best = evaluate(model_ema, testloader, eval_mode, cfg, multiplier=14)

    if rank == 0:
        logger.info('***** FINAL [val]  best mIoU: {:.2f} @epoch-{:}   EMA: {:.2f} @epoch-{:} *****'.format(
            previous_best, best_epoch, previous_best_ema, best_epoch_ema))
        logger.info('***** FINAL [test] @best-val: mIoU: {:.2f}   EMA@best-val-ema: {:.2f} *****\n'.format(
            test_mIoU_best, test_mIoU_ema_best))
        _append_epoch_log(run_dir, 'FINAL best_val_mIoU={:.2f} test_mIoU={:.2f}'.format(
            max(previous_best, 0.0), test_mIoU_best))
        with open(os.path.join(run_dir, 'final_summary.txt'), 'w', encoding='utf-8') as f:
            f.write('val_best_mIoU\t{:.2f}\nval_best_epoch\t{}\n'.format(previous_best, best_epoch))
            f.write('val_best_mIoU_ema\t{:.2f}\nval_best_epoch_ema\t{}\n'.format(previous_best_ema, best_epoch_ema))
            f.write('test_mIoU@best_val\t{:.2f}\ntest_mIoU_ema@best_val_ema\t{:.2f}\n'.format(
                test_mIoU_best, test_mIoU_ema_best))

    # 训练结束后把本次结果追加写入 txt
    if rank == 0:
        record = {
            'run': os.path.basename(os.path.abspath(run_dir)),
            'mIoU': float(previous_best),
            'mIoU_ema': float(previous_best_ema),
            'best_epoch': best_epoch,
            'best_epoch_ema': best_epoch_ema,
            'epochs': cfg['epochs'],
            'finished_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'run_dir': os.path.abspath(run_dir),
            'dataset': cfg['dataset'],
            'backbone': cfg['backbone'],
            'labeled_id_path': labeled_path,
            'test_mIoU': float(test_mIoU_best),
            'test_epoch': best_epoch,
            'test_mIoU_ema': float(test_mIoU_ema_best),
            'test_epoch_ema': best_epoch_ema,
        }
        append_result(args.results_file, record)
        logger.info('[RESULT] run={run} best_mIoU={mIoU:.2f} (epoch {best_epoch}, EMA {mIoU_ema:.2f} '
                    '@epoch {best_epoch_ema}) -> {results}'.format(results=args.results_file, **record))

    if writer is not None:
        writer.close()

def set_seed(seed):
    """固定所有随机源，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多卡
    os.environ['PYTHONHASHSEED'] = str(seed)
    # cudnn 的确定性设置放到 main 里根据 args 处理，避免与 benchmark 冲突
if __name__ == '__main__':
    main()
    # CUDA_VISIBLE_DEVICES=7 sh scripts/train.sh 1 856