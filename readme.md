# QuadraFormer+: Knowledge-Enhanced Unified Multi-Scale Forecasting for Database Workloads

This repository provides the official implementation of **QuadraFormer+**, the extended journal version of our ICDM 2025 paper *“QuadraFormer: Unified Query and Resource Forecasting for Database Workloads.”*

QuadraFormer+ introduces **knowledge-enhanced SQL modeling (join-tree GNN)**, **scale-adaptive multi-resolution forecasting**, and **robust multi-task training**, enabling unified prediction of SQL query parameters and system resource metrics (e.g., CPU, memory, I/O, QPS) under complex, multi-scale workload dynamics.

---

## 🔧 Installation

### 1. Create a Python environment

```bash
conda create -n quadraformer python=3.11.11
conda activate quadraformer
```

### 2. Install PyTorch with CUDA 11.8

```bash
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

The selected Python dependencies are pinned in `requirements.txt` to reduce environment drift.

---

## 💻 Experimental Environment

### Forecasting Environment

The main forecasting experiments were conducted on an NVIDIA RTX A6000 under Windows 10, as reported in the manuscript.

The following software environment was verified for the supplementary experiments:

| Component | Version |
| --- | --- |
| Python | 3.11.11 |
| PyTorch | 2.6.0+cu118 |
| TorchVision | 0.21.0+cu118 |
| CUDA Toolkit | 11.8 |
| cuDNN | 9.1.0 |
| PyTorch Geometric | 2.6.1 |
| SQLGlot | 30.7.0 |
| NumPy | 2.1.3 |
| Pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| THOP | 0.1.1.post2209072238 |

Supplementary experiments and model-side efficiency profiling were conducted on an NVIDIA GeForce GTX 1080 Ti with NVIDIA driver 572.42 recorded for the profiling experiment.

### Database Environment

The downstream index recommendation study uses PostgreSQL, Dexter, and HypoPG.

| Component | Version / Description |
| --- | --- |
| Operating System | Ubuntu 20.04 |
| PostgreSQL | 13.20 |
| Dexter | 0.5.6 (project source archive) |
| HypoPG | Historical installation version not recorded |

Related dependencies:

- [PostgreSQL](https://www.postgresql.org/)
- [Dexter](https://github.com/ankane/dexter)
- [HypoPG](https://github.com/HypoPG/hypopg)

The Dexter source archive corresponds to commit:

`7e6db1a11416677f37624a765d136b4fccf6dce6`

The exact installed Dexter and HypoPG versions on the original replay host remain unverified.

---

## 🚀 Quick Start

All configuration options are defined in `Forecaster/run.py` under the `config = { ... }` section. Run the commands below from the repository root.

To check model construction on CPU without data or checkpoints:

```bash
python -m Forecaster.run --check-model
```

`QuadraFormer` constructs the original `AMS` block. `QuadraFormer_star` (QuadraFormer+) constructs `AMS_new`: its default scale candidates are 1 through 16, with `extractor_tau=1.0` and `dilation_temperature=1.0`. Set `patch_d_min` and `patch_d_max` for a contiguous range, or set `dilation_candidates` to a strictly increasing list to override that range.

With the configured dataset/window files and matching checkpoints in place, run the selected mode:

```bash
python -m Forecaster.run
```

The default is test mode. It requires the matching training and test window arrays (including training arrays for scaler fitting), query metadata for query workloads, and interval arrays when an interval is requested. Supply checkpoints that match the model architecture, input dimension, window, and horizon in `Forecaster/saved_models/`. A checkpoint from the previous initialization may not match these model definitions. This code alignment does not supply missing arrays or checkpoint files.

---

## ⚙️ Example Config (`run.py`)

The following configuration illustrates the main options available in QuadraFormer+. Experimental settings should be adjusted according to the target dataset and forecasting task.

```python
config = {
    "mode": "test",             # [train, test, forecast]
    "interval": 1,              # [None, 1, 6, 12, 24]; QPS: 48
    "data_set": "SDSS",         # [SDSS, tiramisu, tiramisu-sim, alibaba]
    "data_path": r"processed\SDSS\0.1sampling",
    "data_type": "hyper",       # [hyper, sql, resource]

    "model_type": "QuadraFormer_star",
    # Other options:
    # [HistoryMean, QB5000, WFGAN, Stacked_LSTM, Transformer,
    #  PathFormer, QuadraFormer, QuadraFormer_star]
    #  NaiveRepeat, ARIMAModel, RandomForest

    "processed": "True",
    "all_col": "True",
    "less": "False",
    "QPS": "False",

    "window_size": 16,
    "prediction_length": 16,
    "batch_size": 64,

    "learning_rate": 2e-4,
    "early_stopping": 1e-3,
    "epochs": 10,

    "input_dim": None,
    "output_dim": None,

    "tolerance": 1.5,

    "adaptive_patch": "true",
    "patch_d_min": 1,
    "patch_d_max": 16,

    "embed_variant": "gnn",     # ['gnn', 'rand', 'avgw2v']
}
```

---

## 🧩 Project Structure

| File / Folder | Description |
| --- | --- |
| `Forecaster/model.py` | Main model definitions |
| `Forecaster/data_loader.py` | Data loading pipeline |
| `Forecaster/data_process.py` | Preprocessing scripts |
| `Forecaster/metrics_evaluation.py` | Metric computation |
| `Forecaster/layers/` | Attention, dilation, GNN, RevIN, and experts |
| `Forecaster/util/` | Utilities and time features |
| `Forecaster/saved_models/` | Model checkpoints |
| `processed/` | Preprocessed dataset directory |
| `run.py` | Main execution script |
| `requirements.txt` | Pinned Python dependencies |
| `README.md` | Installation and reproduction instructions |

---

## 📊 Datasets

Supported workloads:

- **[SDSS Query Log](https://skyserver.sdss.org/log/en/traffic/)**
- **[BusTracker Workload](https://github.com/linmagit/QueryBot5000)**
- **[Alibaba Cluster Data](https://github.com/alibaba/clusterdata)**

Preprocess with:

```bash
python Forecaster/data_process.py
```

Dataset-specific features and parameter-slot configurations follow the preprocessing procedures described in the manuscript.

---

## 🔬 Reproducibility

### Forecasting Experiments

To reproduce the forecasting experiments:

1. Install the pinned dependencies.
2. Prepare the corresponding workload dataset.
3. Configure the dataset, model, historical window, prediction horizon, and experimental settings in `run.py`.
4. Run training or evaluation using the corresponding execution mode.
5. Evaluate predictions using the provided metric implementation.

The framework supports:

- Next-k workload forecasting.
- Next-ΔT workload forecasting.
- Query-rate forecasting.
- SQL representation ablation.
- Scale-adaptive forecasting.

### Forecast-Assisted Index Recommendation

The downstream study follows the workflow below:

1. Construct the BusTracker-sim workload.
2. Use the first five days for training and historical workload construction.
3. Generate predicted query-level workload features.
4. Reconstruct executable SQL from predicted templates and parameters.
5. Generate index recommendations using Dexter and HypoPG.
6. Create the recommended indexes in PostgreSQL.
7. Replay the fixed held-out workload and measure query throughput.

All evaluated index configurations use the same index budget and held-out replay workload.

The downstream study is intended as a controlled proof of concept for forecast-assisted index recommendation.

---

## 📚 Baseline References

This repository compares against multiple forecasting methods, with adaptations for database workload forecasting:

- **PathFormer** ([GitHub](https://github.com/decisionintelligence/pathformer))
- **Sibyl**: Huang et al. *Sibyl: Forecasting Time-Evolving Query Workloads*, ACM SIGMOD 2024.
- **DBAugur** ([GitHub](https://github.com/gaoyuanning/DBAugur))
- **QueryBot5000** ([GitHub](https://github.com/linmagit/QueryBot5000))
- **Vanilla Transformer**: Vaswani et al., NeurIPS 2017.
- **QuadraFormer** ([GitHub](https://github.com/hswhan/QuadraFormer))

---

## 📄 License

This project is licensed under the MIT License.

Copyright (c) 2025–2026 QuadraFormer+ Authors.

See [LICENSE](LICENSE) for details.

```
Copyright (c) 2025–2026 QuadraFormer+ Authors
```
