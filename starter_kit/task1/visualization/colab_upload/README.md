# Colab upload folder — VA-space grid visualization

This folder contains **all 20 files** you need to upload in Google Colab to get the Error Density grid.

## Contents

- **10 gold files** (20% test): `*_gold.jsonl`
- **10 prediction files**: `*_pred.jsonl`

Pairs (same prefix = one grid cell):

| Gold | Prediction |
|------|-------------|
| eng_restaurant_gold.jsonl | eng_restaurant_pred.jsonl |
| eng_laptop_gold.jsonl | eng_laptop_pred.jsonl |
| rus_restaurant_gold.jsonl | rus_restaurant_pred.jsonl |
| ukr_restaurant_gold.jsonl | ukr_restaurant_pred.jsonl |
| tat_restaurant_gold.jsonl | tat_restaurant_pred.jsonl |
| zho_restaurant_gold.jsonl | zho_restaurant_pred.jsonl |
| zho_laptop_gold.jsonl | zho_laptop_pred.jsonl |
| zho_finance_gold.jsonl | zho_finance_pred.jsonl |
| jpn_hotel_gold.jsonl | jpn_hotel_pred.jsonl |
| jpn_finance_gold.jsonl | jpn_finance_pred.jsonl |

## How to use

1. Open **VA_Space_Grid_Colab.ipynb** in Google Colab.
2. Run Cell 1 (install + import).
3. Run Cell 2 (upload). When the file picker appears, select **all 20 files** from this folder and upload.
4. Run Cell 3, then Cell 4 (generate grid), then Cell 5 (download `va_error_grid.png`).

## Source of files

- **Gold**: copied from `data/test_20/{lang}/` (20% test split).
- **Predictions**: copied from `submission_comprehensive/subtask_1/` (best available predictions for these language–domain pairs).

To refresh this folder (e.g. after new experiment runs), re-copy from the paths in `UPLOAD_SEQUENCE_FOR_GRID.md` in the parent directory.
