# FM-GAD on GF1-WHU

- Dataset: GF1-WHU — single GF-1 scene, 1674 non-overlapping 224×224 patches,
  random 8:1:1 split (train 1340 / val 167 / test 167).
- Split files: `split/` (`1_4`, `1_8`, `1_16` labeled/unlabeled lists, `val.txt`, `test.txt`).
- Config: `configs/gf1.yaml` (edit `data_root` to your dataset path).

```bash
bash train.sh 1_16 1 0.00002   # train with seed 1 at 1/16 labeled ratio
bash eval.sh <path-to-best.pth>
```
