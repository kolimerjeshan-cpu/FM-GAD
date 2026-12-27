import argparse
from datetime import datetime
import gc
import logging
import glob
import os
import shutil
import pprint
import random

import torch
import numpy as np
from torch import nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, AverageMeter, intersectionAndUnion, init_log
from util.dist_helper import setup_distributed










parser = argparse.ArgumentParser(description='Fully-Supervised Training in Semantic Segmentation')
parser.add_argument('--config', default='/home/lbx/research/lbx/lbx2_RS/configs/gf1.yaml', type=str)

parser.add_argument('--pretrained-path', type=str, default=None)
parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--ratios', default='1_2,1_4,1_8,1_16', type=str,
                    help='标注比例列表（1/2 写法也认），labeled 会自动切换到对应目录')
parser.add_argument('--seeds', default='1,2,3', type=str, help='随机种子列表')
parser.add_argument('--split-root', default=None, type=str,
                    help='划分文件根目录（unlabeled 不使用，训练只用 labeled）；'
                         '内部为 1_2/label.txt… 与 val.txt/test.txt')
parser.add_argument('--val-id-path', default='', type=str,
                    help='验证集清单路径；留空则用 {split-root}/val.txt')
parser.add_argument('--test-id-path', default='', type=str,
                    help='测试集清单路径；留空则用 {split-root}/test.txt')
parser.add_argument('--save-root', default='/home/lbx/research/lbx/lbx2_RS', type=str,
                    help='保存根目录；目录名为 {prefix}_{比例}_lr5_{种子}')
parser.add_argument('--prefix', default='save_dpt_gf1_811', type=str,
                    help='目录名前缀，默认 save_dpt_gf1_811，例如 save_dpt_gf1_811_1-2_lr5_1')
parser.add_argument('--results-file', '--results_file', dest='results_file', default='', type=str,
                    help='训练结束后追加汇总结果的 txt（每个 run 一行，含 test 指标）；留空则不写')
parser.add_argument('--eval-every', default=2, type=int,
                    help='每多少轮在验证集上评估一次并据此选 best（默认 1；设 5 表示每 5 轮测一次）')
parser.set_defaults(eval_test_each_epoch=False)
parser.add_argument('--no-eval-test-each-epoch', dest='eval_test_each_epoch', action='store_false',
                    help='关闭"每轮同时在测试集上评估"，只在训练结束后用 best 权重测一次 test')
parser.add_argument('--save-every-epoch', dest='save_every_epoch', action='store_true',
                    help='每个 epoch 都额外保存 checkpoint_epoch_XXX.pth')
parser.add_argument('--save-period', default=5, type=int,
                    help='配合 --save-every-epoch：每隔几个 epoch 存一份（默认 5）')
parser.add_argument('--keep-old', dest='overwrite_old', action='store_false',
                    help='不覆盖旧结果：若 run 目录已存在则跳过（默认是删掉旧目录重跑）')
parser.set_defaults(overwrite_old=True)
parser.add_argument('--no-skip-done', dest='skip_done', action='store_false',
                    help='默认跳过已训练完成的 run（latest.pth 已达到 epochs）；加此参数则不跳过')
parser.add_argument('--fresh', action='store_true',
                    help='（已废弃，默认行为就是覆盖重跑；保留仅为兼容旧命令）')


def _load_ids(split_root, name, subset):
    """读清单，兼容两种写法：
       1) 每行 "image/<subset>/xxx.jpg label/<subset>/xxx.png"（splits/hrc 的格式）；
       2) 每行只有小图名 "xxx"（cloud_segmet_dateset/HRC/split 的格式），自动补全。
    """
    path = os.path.join(split_root, name)
    with open(path, 'r', encoding='utf-8') as f:
        raw = [l.strip() for l in f.read().splitlines() if l.strip()]
    out, fixed = [], 0
    for line in raw:
        parts = line.split()
        if len(parts) >= 2 and '/' in parts[0]:
            out.append(parts[0] + ' ' + parts[1])
        else:
            stem = parts[0]
            if stem.endswith('.jpg') or stem.endswith('.png'):
                stem = os.path.splitext(stem)[0]
            out.append('image/%s/%s.jpg label/%s/%s.png' % (subset, stem, subset, stem))
            fixed += 1
    if fixed:
        print('[INFO] %s: %d 行只有小图名，已自动补成 image/%s/xxx.jpg label/%s/xxx.png'
              % (path, fixed, subset, subset))
    return out


def append_result(results_file, record):
    """把一条 run 的结果追加写入 txt（首次写入时加表头）。"""
    if not results_file:
        return
    results_file = os.path.abspath(results_file)
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    new_file = not os.path.exists(results_file) or os.path.getsize(results_file) == 0
    with open(results_file, 'a', encoding='utf-8') as f:
        if new_file:
            f.write('# run\tbest_mIoU\tbest_epoch\tepochs\tfinished_at\trun_dir\ttest_mIoU\ttest_epoch\n')
        f.write('{run}\t{mIoU:.2f}\t{best_epoch}\t{epochs}\t{finished_at}\t{run_dir}\t{test_mIoU:.2f}\t{test_epoch}\n'
                .format(**record))


def _append_epoch_log(run_dir, line):
    """每个 epoch 结束往 run_dir/epoch_metrics.txt 追加一行，方便直接看/画曲线。"""
    with open(os.path.join(run_dir, 'epoch_metrics.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _result_recorded(results_file, run_name):
    if not results_file or not os.path.exists(results_file):
        return False
    with open(results_file, 'r', encoding='utf-8') as f:
        return any(line.split('\t')[0] == run_name for line in f if line and not line.startswith('#'))


def _read_summary(run_dir):
    """读 run_dir/final_summary.txt，返回 (test_mIoU, val_best_epoch)。"""
    path = os.path.join(run_dir, 'final_summary.txt')
    val = {}
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            if '\t' in line:
                k, v = line.rstrip('\n').split('\t', 1)
                val[k] = v
    try:
        test_m = float(val.get('test_mIoU@best_val', 'nan'))
    except ValueError:
        test_m = float('nan')
    try:
        epoch = int(float(val.get('val_best_epoch', '-1')))
    except ValueError:
        epoch = -1
    return test_m, epoch


def evaluate(model, loader, mode, cfg, multiplier=None):
    model.eval()
    assert mode in ['original', 'center_crop', 'sliding_window']
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()

    with torch.no_grad():
        for img, mask, id in loader:

            img = img.cuda()

            if mode == 'sliding_window':
                grid = cfg['crop_size']
                b, _, h, w = img.shape
                final = torch.zeros(b, 19, h, w).cuda()

                row = 0
                while row < h:
                    col = 0
                    while col < w:
                        pred = model(img[:, :, row: row + grid, col: col + grid])
                        final[:, :, row: row + grid, col: col + grid] += pred.softmax(dim=1)
                        if col == w - grid:
                            break
                        col = min(col + int(grid * 2 / 3), w - grid)
                    if row == h - grid:
                        break
                    row = min(row + int(grid * 2 / 3), h - grid)

                pred = final

            else:
                assert mode == 'original'

                if multiplier is not None:
                    ori_h, ori_w = img.shape[-2:]
                    if multiplier == 512:
                        new_h, new_w = 512, 512
                    else:
                        new_h, new_w = int(ori_h / multiplier + 0.5) * multiplier, int(
                            ori_w / multiplier + 0.5) * multiplier
                    img = F.interpolate(img, (new_h, new_w), mode='bilinear', align_corners=True)

                pred = model(img)

                if multiplier is not None:
                    pred = F.interpolate(pred, (ori_h, ori_w), mode='bilinear', align_corners=True)

            pred = pred.argmax(dim=1)

            intersection, union, target = \
                intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), cfg['nclass'], 255)

            reduced_intersection = torch.from_numpy(intersection).cuda()
            reduced_union = torch.from_numpy(union).cuda()
            reduced_target = torch.from_numpy(target).cuda()

            dist.all_reduce(reduced_intersection)
            dist.all_reduce(reduced_union)
            dist.all_reduce(reduced_target)

            intersection_meter.update(reduced_intersection.cpu().numpy())
            union_meter.update(reduced_union.cpu().numpy())

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10) * 100.0
    mIOU = np.mean(iou_class)

    return mIOU, iou_class


def set_seed(seed):
    """固定所有随机源，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    if args.split_root is None:
        args.split_root = os.path.join(cfg['data_root'], 'split')
    print('[INFO] data_root =', cfg['data_root'], '| split-root =', args.split_root)


    init_log('global', logging.INFO)
    logger = logging.getLogger('global')
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)



    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        logger.info('本次网格: ratios=%s  seeds=%s\n', args.ratios, args.seeds)

    cudnn.enabled = True

    cudnn.benchmark = False
    cudnn.deterministic = True


    ratios = [x for x in args.ratios.replace(',', ' ').replace('/', '_').split() if x]

    ratios = ['1_1' if r in ('1', '1_1', 'full') else r for r in ratios]
    seeds = [int(x) for x in args.seeds.replace(',', ' ').split() if x]
    jobs = [(r, sd) for r in ratios for sd in seeds]
    logger.info('共 %d 个比例 × %d 个种子 = %d 个 run\n', len(ratios), len(seeds), len(jobs))


    val_path = args.val_id_path or os.path.join(args.split_root, 'val.txt')
    test_path = args.test_id_path or os.path.join(args.split_root, 'test.txt')
    for f in (val_path, test_path):
        if not os.path.isfile(f):
            raise SystemExit('[ERROR] 找不到划分文件: {}'.format(f))
    val_ids = _load_ids(os.path.dirname(os.path.abspath(val_path)), os.path.basename(val_path), 'val')
    test_ids = _load_ids(os.path.dirname(os.path.abspath(test_path)), os.path.basename(test_path), 'test')
    eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'

    for idx, (ratio, seed) in enumerate(jobs, 1):
        ratio_tag = '1-1' if ratio == '1_1' else ratio.replace('_', '-')
        run_dir = os.path.join(args.save_root,
                               '{}_{}_lr5_{}'.format(args.prefix, ratio_tag, seed))
        ratio_dir = os.path.join(args.split_root, ratio)
        if ratio == '1_1':
            from pathlib import Path as _P
            _all = sorted(x.stem for x in _P(cfg['data_root'], 'image', 'train').glob('*.jpg'))
            os.makedirs(ratio_dir, exist_ok=True)
            _P(ratio_dir, 'label.txt').write_text('\n'.join(_all) + '\n', encoding='utf-8')
        lab_name = 'labeled.txt' if os.path.isfile(os.path.join(ratio_dir, 'labeled.txt')) else 'label.txt'
        if not os.path.isfile(os.path.join(ratio_dir, lab_name)):
            raise SystemExit('[ERROR] 找不到划分文件: {}'.format(os.path.join(ratio_dir, lab_name)))
        ids_l = _load_ids(ratio_dir, lab_name, 'train')

        if rank == 0:
            logger.info('=' * 78)
            logger.info('[%d/%d] 比例=%s  seed=%d  ->  %s', idx, len(jobs), ratio, seed, run_dir)
            logger.info('labeled=%d 条  val=%d 条  test=%d 条', len(ids_l), len(val_ids), len(test_ids))


        if args.overwrite_old and os.path.isdir(run_dir):
            if rank == 0:
                n_old = len(os.listdir(run_dir))
                logger.info('***** 覆盖旧结果：删除已有目录 %s（%d 个文件）*****', run_dir, n_old)
                shutil.rmtree(run_dir, ignore_errors=True)
            torch.distributed.barrier()

        run_name = os.path.basename(os.path.abspath(run_dir))


        if args.skip_done and not args.overwrite_old:
            ck = _done_checkpoint(run_dir, cfg['epochs'])
            if ck is not None:
                if rank == 0:
                    logger.info('***** 跳过：该 run 已完成（epoch=%d，best mIoU=%.2f）*****\n',
                                int(ck.get('epoch', -1)), float(ck.get('previous_best', 0.0)))
                    if args.results_file and not _result_recorded(args.results_file, run_name):
                        test_mIoU, t_epoch = _read_summary(run_dir)
                        append_result(args.results_file, {
                            'run': run_name, 'mIoU': float(ck.get('previous_best', 0.0)),
                            'best_epoch': int(ck.get('best_epoch', -1)), 'epochs': cfg['epochs'],
                            'finished_at': 'skipped(already done)', 'run_dir': os.path.abspath(run_dir),
                            'test_mIoU': test_mIoU, 'test_epoch': t_epoch,
                        })
                continue

        try:
            record = train_one(ratio_tag, seed, cfg, args, logger, rank, world_size, run_dir,
                               ids_l, val_ids, test_ids, eval_mode)
            if rank == 0 and record is not None:
                append_result(args.results_file, record)
                logger.info('[RESULT] run=%s best_mIoU=%.2f @epoch-%d  test_mIoU=%.2f  -> %s\n',
                            run_name, record['mIoU'], record['best_epoch'], record['test_mIoU'],
                            args.results_file or '(未写结果文件)')
        finally:
            if rank == 0:
                for h in list(logger.handlers):
                    if isinstance(h, logging.FileHandler) and \
                            os.path.dirname(getattr(h, 'baseFilename', '')) == os.path.abspath(run_dir):
                        logger.removeHandler(h)
                        h.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if rank == 0:
        logger.info('=' * 78)
        logger.info('全部 %d 个 run 结束', len(jobs))


def _done_checkpoint(run_dir, epochs):
    ckpt = os.path.join(run_dir, 'latest.pth')
    if not os.path.exists(ckpt):
        return None
    try:
        ck = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
        return ck if int(ck.get('epoch', -1)) >= int(epochs) - 1 else None
    except Exception:
        return None


def train_one(ratio_tag, seed, cfg, args, logger, rank, world_size, run_dir,
              ids_l, val_ids, test_ids, eval_mode):
    """单个 run：固定种子 → 全监督训练（只用 labeled）→ 每轮在 val/test 上评估。返回结果记录。"""
    set_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(run_dir, 'train.log'), mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter('[%(asctime)s][%(levelname)8s] %(message)s'))
        logger.addHandler(fh)
        logger.info('***** 比例=%s  seed=%d  save=%s *****', ratio_tag, seed, run_dir)
        logger.info('配置: dataset=%s  epochs=%s  batch=%s  lr=%s  crop=%s',
                    cfg['dataset'], cfg['epochs'], cfg['batch_size'], cfg['lr'], cfg['crop_size'])
        logger.info('labeled=%d 条（unlabeled 不使用）', len(ids_l))
        writer = SummaryWriter(run_dir)
    else:
        writer = None

    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass']})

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
        logger.info('Total params: {:.1f}M\n'.format(count_params(model)))

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda(local_rank)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )

    if cfg['criterion']['name'] == 'CELoss':
        criterion = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    n_upsampled = {
        'pascal': 3000,
        'cityscapes': 3000,
        'ade20k': 6000,
        'coco': 30000,
        'Potsdam': 3000,
        'deepglobe': 3000,
        'loveda': 3000,
        'hrc': 480,
        'gf1': 800,
    }

    nsample = len(ids_l)
    trainset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'], ids_l,
        nsample=nsample
    )
    valset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'val', id_path=val_ids
    )
    testset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'test', id_path=test_ids
    )

    trainsampler = torch.utils.data.distributed.DistributedSampler(trainset)
    trainloader = DataLoader(
        trainset, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True,
        sampler=trainsampler, persistent_workers=True, prefetch_factor=4
    )

    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(
        valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )
    testsampler = torch.utils.data.distributed.DistributedSampler(testset)
    testloader = DataLoader(
        testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=testsampler
    )

    iters = 0
    total_iters = len(trainloader) * cfg['epochs']
    previous_best = 0.0
    best_epoch = 0
    epoch = -1

    best_state = None

    if os.path.exists(os.path.join(run_dir, 'latest.pth')):
        checkpoint = torch.load(os.path.join(run_dir, 'latest.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint.get('previous_best', 0.0)
        best_epoch = checkpoint.get('best_epoch', 0)

        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    best_pth = os.path.join(run_dir, 'best.pth')
    if os.path.exists(best_pth):
        try:
            best_state = torch.load(best_pth, map_location='cpu', weights_only=False)['model']
        except Exception as e:
            if rank == 0:
                logger.info('读取 best.pth 失败（%s），训练结束后将改用 latest.pth 测 test', e)

    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, LR: {:.7f}, Previous best: {:.2f}'.format(
                epoch, optimizer.param_groups[0]['lr'], previous_best))

        model.train()
        total_loss = AverageMeter()

        trainsampler.set_epoch(epoch)

        for i, (img, mask) in enumerate(trainloader):

            img, mask = img.cuda(), mask.cuda()

            pred = model(img)

            loss = criterion(pred, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss.update(loss.item())

            iters = epoch * len(trainloader) + i
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss.item(), iters)

            if (i % max(1, len(trainloader) // 8) == 0) and (rank == 0):
                logger.info('Iters: {:}, Total loss: {:.3f}'.format(i, total_loss.avg))


        is_last = (epoch + 1) == cfg['epochs']
        do_val = (args.eval_every <= 1) or (((epoch + 1) % args.eval_every) == 0) or is_last
        test_mIoU, test_iou_class = float('nan'), []
        if not do_val:
            if rank == 0:
                logger.info('***** epoch %d 跳过验证（每 %d 轮测一次），best 仍为 %.2f @epoch-%d *****',
                            epoch, args.eval_every, previous_best, best_epoch)
            mIoU, iou_class = -1.0, []
            test_mIoU, test_iou_class = float('nan'), []
        else:

            mIoU, iou_class = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
        if do_val and args.eval_test_each_epoch:

            test_mIoU, test_iou_class = evaluate(model, testloader, eval_mode, cfg, multiplier=14)

        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation [val] ***** >>>> Class [{:} {:}] '
                            'IoU: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('***** Evaluation [val] {} ***** >>>> MeanIoU: {:.2f}'.format(eval_mode, mIoU))
            if args.eval_test_each_epoch:
                for (cls_idx, iou) in enumerate(test_iou_class):
                    logger.info('***** Evaluation [test] ***** >>>> Class [{:} {:}] '
                                'IoU: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('')

            _append_epoch_log(run_dir, 'epoch={} t={} val_mIoU={:.2f} test_mIoU={}'.format(
                epoch, datetime.now().strftime('%H:%M:%S'), mIoU,
                '{:.2f}'.format(test_mIoU) if args.eval_test_each_epoch else '-'))

            writer.add_scalar('eval/val_mIoU', mIoU, epoch)
            if args.eval_test_each_epoch:
                writer.add_scalar('eval/test_mIoU', test_mIoU, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/val_%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)
                if args.eval_test_each_epoch:
                    writer.add_scalar('eval/test_%s_IoU' % (CLASSES[cfg['dataset']][i]), test_iou_class[i], epoch)


        is_best = do_val and (mIoU >= previous_best)
        if do_val:
            previous_best = max(mIoU, previous_best)
        if is_best:
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
                'best_epoch': best_epoch,
                'dataset': cfg['dataset'],
                'nclass': cfg['nclass'],
                'backbone': cfg['backbone'],
            }


            if is_best:
                torch.save(checkpoint, os.path.join(run_dir, 'best.pth'))

            if epoch + 1 == cfg['epochs'] or is_best:
                torch.save(checkpoint, os.path.join(run_dir, 'latest.pth'))
            if args.save_every_epoch and (epoch + 1) % max(1, args.save_period) == 0:
                torch.save(checkpoint, os.path.join(run_dir, 'checkpoint_epoch_{:03d}.pth'.format(epoch)))

    torch.distributed.barrier()


    state = best_state
    if state is None and os.path.exists(os.path.join(run_dir, 'latest.pth')):
        state = torch.load(os.path.join(run_dir, 'latest.pth'), map_location='cpu',
                           weights_only=False).get('model')
    test_mIoU_best = float('nan')
    if state is not None:
        model.load_state_dict(state, strict=False)
        model.eval()
        test_mIoU_best, test_iou_best = evaluate(model, testloader, eval_mode, cfg, multiplier=14)
        if rank == 0:
            logger.info('***** FINAL [test] @best-val (epoch {}): mIoU {:.2f}  {} *****'.format(
                best_epoch, test_mIoU_best,
                ', '.join('{} {:.2f}'.format(CLASSES[cfg['dataset']][i], v)
                          for i, v in enumerate(test_iou_best))))

    if rank == 0:
        logger.info('***** FINAL [val] best mIoU: {:.2f} @epoch-{:} *****'.format(previous_best, best_epoch))
        _append_epoch_log(run_dir, 'FINAL best_val_mIoU={:.2f} test_mIoU={:.2f}'.format(previous_best, test_mIoU_best))
        with open(os.path.join(run_dir, 'final_summary.txt'), 'w', encoding='utf-8') as f:
            f.write('val_best_mIoU\t{:.2f}\nval_best_epoch\t{}\n'.format(previous_best, best_epoch))
            f.write('test_mIoU@best_val\t{:.2f}\n'.format(test_mIoU_best))

    if writer is not None:
        writer.close()

    return {
        'run': os.path.basename(os.path.abspath(run_dir)),
        'mIoU': float(previous_best), 'best_epoch': int(best_epoch),
        'epochs': cfg['epochs'],
        'finished_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'run_dir': os.path.abspath(run_dir),
        'test_mIoU': float(test_mIoU_best), 'test_epoch': int(best_epoch),
    }

if __name__ == '__main__':
    main()