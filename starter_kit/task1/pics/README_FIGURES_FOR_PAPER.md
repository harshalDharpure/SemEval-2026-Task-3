# Figures for the Paper

Place here any image files that the paper includes via `\includegraphics`.

---

## How to get the image (step-by-step)

1. **Install dependencies** (from `task1/` or your env):
   ```bash
   pip install matplotlib seaborn pandas numpy scipy
   ```

2. **Have a prediction file** in the same format as the gold file (same IDs, `Aspect_VA` with `VA` strings like `"5.2#6.1"`).  
   - If you don’t have one: run your model on the **same split** as the gold file (e.g. `data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl`) and save predictions to a JSONL file.

3. **Run the visualization script** from the **`task1/`** directory (so paths like `data/...` and `visualization/...` work):

   **VA-space images (error matrix, scatter, density, quadrants):**
   ```bash
   cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1

   python visualization/visualization_va_space.py \
     -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
     -p PATH_TO_YOUR_PREDICTIONS.jsonl \
     -o visualization/va_space_plots \
     -n "XLM-RoBERTa"
   ```
   Replace `PATH_TO_YOUR_PREDICTIONS.jsonl` with your prediction file (e.g. from `experiments/.../subtask_1/pred_eng_restaurant.jsonl` or wherever you save predictions for this gold split).

   **RMSE/MSE heatmap by aspect:**
   ```bash
   python visualization/visualization_heatmap.py \
     -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
     -p PATH_TO_YOUR_PREDICTIONS.jsonl \
     -o visualization/heatmaps_png \
     -n "XLM-RoBERTa" \
     -m both
   ```

4. **Find the image:** it is saved in the `-o` folder:
   - VA-space: `visualization/va_space_plots/*.png`
   - Heatmap: `visualization/heatmaps_png/*_RMSE_heatmap.png` (and `*_MSE_heatmap.png`)

5. **Use it in the paper:** copy the PNG you want into **`pics/`**, then in `main.tex` add:
   ```latex
   \includegraphics[width=\linewidth]{pics/your_figure_name.png}
   ```

---

## Expected by the paper (main.tex)

- **`pipeline.png`** – Two-stage training pipeline diagram (input → model → VA outputs).  
  Create this diagram (e.g. in Draw.io, PowerPoint, or TikZ) and save as `pipeline.png`.

## Generating visualizations for the paper

Scripts that produce plots (RMSE misalignment, heatmaps, VA-space plots) live in:

**`../visualization/`**

### 1. RMSE / MSE heatmaps (by aspect category)

- **Script:** `visualization/visualization_heatmap.py`
- **Usage (single model):**
  ```bash
  python visualization/visualization_heatmap.py \
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
      -p <path-to-prediction.jsonl> \
      -o visualization/heatmaps_png \
      -n "Experiment 3" \
      -m both
  ```
- **Output:** `*_RMSE_heatmap.png`, `*_MSE_heatmap.png`, `comparison_*.png` in `-o` directory.

### 2. VA-space visualizations (RMSE misalignment, error matrix, scatter)

- **Script:** `visualization/visualization_va_space.py`
- **Usage:**
  ```bash
  python visualization/visualization_va_space.py \
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
      -p <path-to-prediction.jsonl> \
      -o visualization/va_space_plots \
      -n "Experiment 3"
  ```
- **Output (in `-o` directory):**
  - `*_va_space_error_matrix.png` – error matrix in VA space (RMSE misalignment)
  - `*_prediction_shifts.png` – gold vs predicted scatter
  - `*_error_density_va_space.png` – error density in VA space
  - `*_va_quadrant_analysis.png` – quadrant analysis

### 3. Aspect-level heatmaps (by language/domain)

- **Script:** `visualization/heatmap_aspect_errors.py`
- **Output:** `heatmap_{lang}_{domain}_rmse_both.png` etc. (see `visualization/README.md`).

### 4. Colab notebook (all-in-one)

- **File:** `visualization/Heatmap_Visualization_Colab.ipynb`  
  Run in Google Colab to generate heatmaps and VA-space plots.

## Adding a figure to the paper

1. Generate the plot with one of the scripts above (or draw `pipeline.png`).
2. Copy the PNG/PDF into **`pics/`**, e.g.:
   - `pics/pipeline.png`
   - `pics/rmse_misalignment_eng.png`
   - `pics/va_space_error_matrix.png`
3. In `main.tex`, include it, e.g.:
   ```latex
   \includegraphics[width=\linewidth]{pics/rmse_misalignment_eng.png}
   ```
   and add a `\caption{...}` and `\label{fig:...}`.

## Dependencies

```bash
pip install matplotlib seaborn pandas numpy scipy
```
