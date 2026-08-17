# GI-Fed-MoE-XAI

**Personalized Federated Learning with Mixture-of-Experts Gating and Explainability-Weighted Aggregation for Multiclass Gastrointestinal Disease Detection**

This repository contains the complete implementation for a federated learning framework designed to diagnose gastrointestinal diseases using the Kvasir dataset. The architecture leverages a Hybrid ViT-L/32 + MaxViT-L backbone, a Mixture-of-Experts (MoE) gating mechanism, and an XAI-weighted aggregation server.

## Overview

The workflow is broken down into modular Jupyter Notebooks designed to be executed on **Kaggle** due to computation and memory requirements. 

1. **Notebook 01:** Data Preparation & Dirichlet Non-IID Partitioning.
2. **Notebook 02:** Phase A Feature Extraction (Extracts backbones features once to `.npz` caches).
3. **Notebook 03:** Centralized Training Sanity Check (Validates baseline model).
4. **Notebook 04:** Phase B Federated Learning Experiments (FL iterations, ablation, and RQ testing).
5. **Notebook 05:** Statistical Validation (Friedman test, Holm post-hoc, Wilcoxon).
6. **Notebook 06:** Phase C XAI Analysis (Grad-CAM++ visualizations and MoE expert usage analysis).

---

## Guide: How to Run this Project on Kaggle

Since this project uses caching to bypass the 30-hour Kaggle GPU limit and requires specific dataset paths, please follow this step-by-step guide carefully.

### Step 1: Push Local Code to GitHub
Kaggle Notebooks pull the latest code directly from GitHub. Before moving to Kaggle, you need to push this project to your GitHub account:

1. Open a terminal in your project directory.
2. Run the following commands:
   ```bash
   git init
   git add .
   git commit -m "Initial commit for Kaggle pipeline"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/gi-fed-moe-xai.git
   git push -u origin main
   ```
*(Replace `<YOUR_USERNAME>` with your actual GitHub username).*

### Step 2: Prepare Notebook 01 (Data Prep)
1. Go to [Kaggle](https://www.kaggle.com/) and click **Create → Notebook**.
2. **Add Data**: Click on `Add Data` (top right), search for `Kvasir Dataset` (uploaded by `meetnagadia`), and add it. 
   *(Its path will be `/kaggle/input/datasets/meetnagadia/kvasir-dataset/kvasir-dataset`)*
3. Set the environment to **No GPU** (this notebook is just for generating partitions and exploring images).
4. **File → Import Notebook**: Upload the file `notebooks/01_data_prep_and_partition.ipynb` from your local machine.
5. In the notebook, update the `YOUR_USERNAME` in the `!git clone` cell to your GitHub username.
6. Click **Run All**.
7. Once finished, download the generated outputs if needed, though they will be generated rapidly next time anyway.

### Step 3: Run Notebook 02 (Phase A: Feature Extraction)
**This is the most computationally expensive step.**
1. Create a new Kaggle Notebook, or clear the previous one.
2. Ensure you add the Kvasir Dataset again.
3. **Enable GPU**: On the right panel, under *Accelerator*, select **GPU T4 x2** or **GPU P100**.
4. **Import Notebook**: Upload `notebooks/02_phase_a_feature_extraction.ipynb`.
5. Update your GitHub username in the `!git clone` cell.
6. Click **Run All**. This will take ~1.5 - 2.5 hours.
7. **CRITICAL STEP**: Once execution is finished, Kaggle will have generated several `.npz` files in `/kaggle/working`. Download these files to your local machine:
   - `kvasir_features_cache.npz`
   - `kvasir_features_aug1.npz`
   - `kvasir_features_aug2.npz`
   - `kvasir_features_aug3.npz`
   - `kvasir_features_biased.npz`
8. **Upload to Kaggle as a Dataset**: Go to Kaggle → **Datasets** → **New Dataset**. Upload these `.npz` files and name the dataset something like `kvasir-extracted-features`.

### Step 4: Run FL Experiments (Notebooks 03 & 04)
1. Create a new Kaggle Notebook.
2. **Add Data**: This time, add **two** datasets: 
   - The original Kvasir dataset.
   - Your newly uploaded `kvasir-extracted-features` dataset.
3. Import `notebooks/03_centralized_sanity_check.ipynb` and run it (Minimal GPU needed, ~5 mins).
4. Once validated, import `notebooks/04_phase_b_fl_experiments.ipynb`.
5. **Important**: Change the `CACHE_DIR` variable in the notebooks to point to your new dataset path (e.g., `/kaggle/input/kvasir-extracted-features`).
6. Click **Run All**. This will run all the federated learning experiments very fast using the cached features.
7. Download the `.csv` logs from the `results/logs` folder that appears in the output.

### Step 5: Statistical and XAI Validation (Notebooks 05 & 06)
1. Import `notebooks/05_statistical_analysis.ipynb`. You can run this without a GPU. Upload the `.csv` logs generated from Step 4 into the `/kaggle/working/results/logs` directory, or map them if you saved them as a dataset.
2. For `notebooks/06_phase_c_xai_analysis.ipynb`, enable **GPU**. It will load the original images, rebuild the full model, load the best checkpoint weights from Phase B, and generate all Grad-CAM++ visualizations.

---

## Directory Structure
- `src/` — All core Python modules (Models, FL Server/Client, XAI, Stats, Data Loaders).
- `notebooks/` — Sequence of Kaggle-ready `.ipynb` files.
- `config/` — YAML configurations for hyperparameters and FL settings.
- `data/` — Split manifolds and Kvasir dataloaders.
- `results/` — Auto-generated CSVs, plots, Grad-CAM panels, and tables.
