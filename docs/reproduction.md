# EquiQ-LLM Reproduction Manual

## 1. Environment Setup
```bash
conda create -n equiq python=3.11 -y
conda activate equiq
pip install -r requirements.txt
```

## 2. Benchmark Execution
Train all seven models with seed `1755`. The script writes checkpoints and benchmark reports into the current project. For a presentation, the included checkpoints and results are ready to load.
```bash
python training/run_benchmarks.py
```

## 3. Diagnostics & Hardware Bridge
```bash
python diagnostics/barren_plateau_analyzer.py
python diagnostics/noise_robustness_eval.py
python quantum/qpu_hardware_runner.py
```

## 4. Interactive Workstation
```bash
streamlit run dashboard/app.py
```
