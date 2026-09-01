# DMML-HGSOC

Code and configuration files for the DMML framework described in
“Multimodal Deep Learning of Histopathology, Clinical Data, and CT Radiomics
for Platinum Response and Survival in High-Grade Serous Ovarian Cancer.”

The repository contains model definitions, training and evaluation scripts,
and experiment configurations. Data, trained weights, predictions, and
patient-level results are not distributed.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --config configs/dmml_main.yaml
python scripts/eval_checkpoint.py --help
```
