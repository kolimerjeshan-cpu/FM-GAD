import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage


class ProbOhemCrossEntropy2d_gd(nn.Module):
    def __init__(self, ignore_index, reduction='mean', thresh=0.7, min_kept=256,
                 down_ratio=1, use_weight=False,

                 use_gaussian_weight=False,
                 out_idx=[1, 2],
                 sigma=3.0):
        super(ProbOhemCrossEntropy2d_gd, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        self.down_ratio = down_ratio


        if isinstance(out_idx, int):
            self.out_idx = [out_idx]
        else:
            self.out_idx = out_idx

        self.sigma = sigma
        self.use_gaussian_weight = use_gaussian_weight

        if use_weight:
            weight = torch.FloatTensor(
                [0.8373, 0.918, 0.866, 1.0345, 1.0166, 0.9969, 0.9754, 1.0489,
                 0.8786, 1.0023, 0.9539, 0.9843, 1.1116, 0.9037, 1.0865, 1.0955,
                 1.0865, 1.1529, 1.0507])
            self.criterion = torch.nn.CrossEntropyLoss(reduction=reduction,
                                                       weight=weight,
                                                       ignore_index=ignore_index)
        else:
            self.criterion = torch.nn.CrossEntropyLoss(reduction=reduction,
                                                       ignore_index=ignore_index)

    def forward(self, pred, target):
        b, c, h, w = pred.size()


        if self.use_gaussian_weight:

            out_msk = torch.zeros_like(target, dtype=torch.bool)
            for idx in self.out_idx:
                out_msk = out_msk | (target == idx)


            pixel_weights = torch.ones_like(target, dtype=torch.float32, device=target.device)


            if out_msk.any():
                gaussian_weights = self._create_gaussian_weights(out_msk, self.sigma)
                pixel_weights[out_msk] = gaussian_weights[out_msk]


            pixel_weights[target == self.ignore_index] = 0.0
        else:

            pixel_weights = torch.ones_like(target, dtype=torch.float32, device=target.device)
            pixel_weights[target == self.ignore_index] = 0.0


        target_flat = target.view(-1)
        valid_mask = target_flat.ne(self.ignore_index)
        target_valid = target_flat * valid_mask.long()
        num_valid = valid_mask.sum()

        prob = F.softmax(pred, dim=1)
        prob = (prob.transpose(0, 1)).reshape(c, -1)

        if self.min_kept > num_valid:
            pass
        elif num_valid > 0:
            prob = prob.masked_fill_(~valid_mask, 1)
            mask_prob = prob[target_valid, torch.arange(len(target_valid), dtype=torch.long)]
            threshold = self.thresh
            if self.min_kept > 0:
                index = mask_prob.argsort()
                threshold_index = index[min(len(index), self.min_kept) - 1]
                if mask_prob[threshold_index] > self.thresh:
                    threshold = mask_prob[threshold_index]
                kept_mask = mask_prob.le(threshold)


                kept_mask_full = kept_mask.clone()
                target_flat = target_flat * kept_mask_full.long()
                valid_mask = valid_mask * kept_mask_full

                pixel_weights_flat = pixel_weights.view(-1)
                pixel_weights_flat = pixel_weights_flat * kept_mask_full.float()
                pixel_weights = pixel_weights_flat.view(b, h, w)


        target_flat = target_flat.masked_fill_(~valid_mask, self.ignore_index)
        target = target_flat.view(b, h, w)



        ce_loss = F.cross_entropy(pred, target, reduction='none', ignore_index=self.ignore_index)


        weighted_ce_loss = ce_loss * pixel_weights


        valid_pixel_count = (target != self.ignore_index).sum().float()
        if valid_pixel_count > 0:
            loss = weighted_ce_loss.sum() / valid_pixel_count
        else:
            loss = torch.tensor(0.0, device=pred.device)

        return loss

    def _create_gaussian_weights(self, out_mask, sigma=3.0):
        
        B, H, W = out_mask.shape
        device = out_mask.device
        weights = torch.ones(B, H, W, device=device)

        for b in range(B):
            if not out_mask[b].any():
                continue


            ood_mask_np = out_mask[b].cpu().numpy().astype(np.uint8)


            distance = ndimage.distance_transform_edt(ood_mask_np)


            max_dist = distance.max()
            if max_dist > 0:

                distance_weights = 2.0 * (distance / max_dist)
            else:
                distance_weights = np.ones_like(distance)


            smoothed_weights = ndimage.gaussian_filter(distance_weights, sigma=sigma)


            smoothed_tensor = torch.from_numpy(smoothed_weights).float().to(device)
            weights[b][out_mask[b]] = smoothed_tensor[out_mask[b].cpu().numpy()]

        return weights