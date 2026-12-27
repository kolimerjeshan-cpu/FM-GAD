# FM-GAD on CloudSEN12

- Dataset: CloudSEN12 — Sentinel-2 cloud/cloud-shadow segmentation,
  512×512 images, 1920/240/240 patch-level split.
- Split files: `split/` (`1_4`, `1_8`, `1_16`, `val.txt`, `test.txt`).
- Config: `configs/cloudsen12_1920.yaml` (edit `data_root`).

```bash
bash train.sh 1_16 1 0.00002
bash eval.sh <path-to-best.pth>
```
