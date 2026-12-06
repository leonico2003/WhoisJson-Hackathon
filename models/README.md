# models/

Pesos finales del modelo consolidado **`Exp-21-22C-fp16-100pct`** (`0.50491` en el Public Leaderboard de Kaggle; `0.3994` en validación temporal estricta `16–30 jun`), entrenado sobre el `100%` de `data/train.npz` por `train/submission_notebook.ipynb` y consumido directamente por `app/predictor.py`.

- **Peso total:** `81.66 MB` en `43` archivos (`< 100 MB` límite de GitHub, almacenados directamente aquí sin necesidad de enlaces externos).
- **Formato:** solo `state_dict()` en `fp16` (sin estado del optimizador), 6 árboles `LightGBM` (`.txt`), estadísticas en `stats.pt`, banco compacto de análogos en `analog_rh.pt` (`uint8`/`fp16`) y manifiesto en `bundle_config.json`.
