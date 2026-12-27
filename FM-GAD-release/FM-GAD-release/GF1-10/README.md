# FM-GAD on GF1-10

- Dataset: GF1-10 — 10 GF-1 scenes, 200 patches per scene, **scene-level 8:1:1 split**
  (train 8 scenes / val 1 scene / test 1 scene).
- Split files: `split/` (`1_4`, `1_8`, `1_16`, `val.txt`, `test.txt`).
- Config: `configs/gf1_ds10_200_new.yaml` (edit `data_root`).

```bash
bash train.sh 1_16 1 0.00002
bash eval.sh <path-to-best.pth>
```
