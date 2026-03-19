# Files to Upload for VA-Space Grid Visualization (Colab)

Use this order so the Colab notebook builds the **Error Density** grid correctly.

---

## Step 1: Prepare files on your machine

From your **task1** folder, copy each file below and **rename** it exactly as in the "Upload as" column. Put all renamed files in one folder (e.g. `grid_upload`).

### Gold files (20% test) — copy and rename

| # | Copy from (under task1/) | Upload as (exact name) |
|---|---------------------------|-------------------------|
| 1 | `data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl` | `eng_restaurant_gold.jsonl` |
| 2 | `data/test_20/eng/eng_laptop_train_alltasks_test_20.jsonl` | `eng_laptop_gold.jsonl` |
| 3 | `data/test_20/rus/rus_restaurant_train_alltasks_test_20.jsonl` | `rus_restaurant_gold.jsonl` |
| 4 | `data/test_20/ukr/ukr_restaurant_train_alltasks_test_20.jsonl` | `ukr_restaurant_gold.jsonl` |
| 5 | `data/test_20/tat/tat_restaurant_train_alltasks_test_20.jsonl` | `tat_restaurant_gold.jsonl` |
| 6 | `data/test_20/zho/zho_restaurant_train_alltasks_test_20.jsonl` | `zho_restaurant_gold.jsonl` |
| 7 | `data/test_20/zho/zho_laptop_train_alltasks_test_20.jsonl` | `zho_laptop_gold.jsonl` |
| 8 | `data/test_20/zho/zho_finance_train_task1_test_20.jsonl` | `zho_finance_gold.jsonl` |
| 9 | `data/test_20/jpn/jpn_hotel_train_alltasks_test_20.jsonl` | `jpn_hotel_gold.jsonl` |
| 10 | `data/test_20/jpn/jpn_finance_train_task1_test_20.jsonl` | `jpn_finance_gold.jsonl` |

### Prediction files (best model per lang–domain) — copy and rename

| # | Copy from (under task1/) | Upload as (exact name) |
|---|---------------------------|-------------------------|
| 1 | `experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl` | `eng_restaurant_pred.jsonl` |
| 2 | `experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_laptop.jsonl` | `eng_laptop_pred.jsonl` |
| 3 | `experiments/exp3_pretrain_finetune_base_language_specific_rus_finetune/subtask_1/_converted/pred_rus_restaurant.jsonl` | `rus_restaurant_pred.jsonl` |
| 4 | `experiments/exp3_pretrain_finetune_base_language_specific_ukr_finetune/subtask_1/_converted/pred_ukr_restaurant.jsonl` | `ukr_restaurant_pred.jsonl` |
| 5 | `experiments/exp3_pretrain_finetune_base_language_specific_tat_finetune/subtask_1/_converted/pred_tat_restaurant.jsonl` | `tat_restaurant_pred.jsonl` |
| 6 | `experiments/exp3_pretrain_finetune_base_language_specific_zho_finetune/subtask_1/_converted/pred_zho_restaurant.jsonl` | `zho_restaurant_pred.jsonl` |
| 7 | `experiments/exp1_direct_finetune_base_language_specific_zho/subtask_1/_converted/pred_zho_laptop.jsonl` | `zho_laptop_pred.jsonl` |
| 8 | `experiments/exp1_direct_finetune_base_language_specific_zho/subtask_1/_converted/pred_zho_finance.jsonl` | `zho_finance_pred.jsonl` |
| 9 | `experiments/exp3_pretrain_finetune_base_language_specific_jpn_finetune/subtask_1/_converted/pred_jpn_hotel.jsonl` | `jpn_hotel_pred.jsonl` |
| 10 | `experiments/exp3_pretrain_finetune_base_language_specific_jpn_finetune/subtask_1/_converted/pred_jpn_finance.jsonl` | `jpn_finance_pred.jsonl` |

**If `_converted` doesn’t exist:** use `subtask_1/pred_{lang}_{domain}.jsonl` instead (and run the evaluation converter first if needed).

---

## Step 2: Run Colab cells in this order

| Order | What to do |
|-------|------------|
| 1 | Run **Cell 1** (Install and import). Wait until it finishes. |
| 2 | Run **Cell 2** (Upload). When the file picker appears, select **all 20 files** (10 `*_gold.jsonl` + 10 `*_pred.jsonl`) from your prepared folder. Upload in one go. |
| 3 | Run **Cell 3** (Build config and functions). |
| 4 | Run **Cell 4** (Generate grid). The figure will appear. |
| 5 | Run **Cell 5** (Download). `va_error_grid.png` will download. |

---

## Step 3: Upload sequence (what to select in the picker)

When Colab asks for files, select these **20 files** (order doesn’t matter):

**Gold (10):**
- `eng_restaurant_gold.jsonl`
- `eng_laptop_gold.jsonl`
- `rus_restaurant_gold.jsonl`
- `ukr_restaurant_gold.jsonl`
- `tat_restaurant_gold.jsonl`
- `zho_restaurant_gold.jsonl`
- `zho_laptop_gold.jsonl`
- `zho_finance_gold.jsonl`
- `jpn_hotel_gold.jsonl`
- `jpn_finance_gold.jsonl`

**Predictions (10):**
- `eng_restaurant_pred.jsonl`
- `eng_laptop_pred.jsonl`
- `rus_restaurant_pred.jsonl`
- `ukr_restaurant_pred.jsonl`
- `tat_restaurant_pred.jsonl`
- `zho_restaurant_pred.jsonl`
- `zho_laptop_pred.jsonl`
- `zho_finance_pred.jsonl`
- `jpn_hotel_pred.jsonl`
- `jpn_finance_pred.jsonl`

---

## Smaller grid (fewer languages/domains)

To get a smaller grid, upload only the pairs you want. Each pair must be:

- `{lang}_{domain}_gold.jsonl`
- `{lang}_{domain}_pred.jsonl`

Example: only English + Chinese restaurant:

1. `eng_restaurant_gold.jsonl` + `eng_restaurant_pred.jsonl`
2. `zho_restaurant_gold.jsonl` + `zho_restaurant_pred.jsonl`

Upload those 4 files in Cell 2; the grid will have 2 language–domain cells.
