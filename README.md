# SCEF

PyTorch implementation of **Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration Framework (SCEF)** for multimodal sentiment analysis.

The repository is organized in a compact paper-code style similar to common academic repositories such as CE-Net: method overview, environment setup, data preparation, training command, and citation placeholder.

## Overview

SCEF contains three main components:

- **SCPS**: Semantic Causal Purification and Stabilization for textual representations.
- **CTHE**: Causal Time-Frequency Heterogeneous Enhancement for audio and visual representations.
- **ERA**: Energy-Inspired Recalibration and Arbitration for multimodal fusion.

The training script prints epoch-level training and testing metrics only. It does not select or save the best checkpoint according to test-set performance.

## Project Structure

```text
.
|-- train.py
|-- dataset/
|   `-- .gitkeep
|-- networks/
|   |-- __init__.py
|   `-- SentiLARE/
|       |-- __init__.py
|       |-- modeling_sentilr.py
|       `-- modeling_sentilr_roberta.py
|-- pretrained_model/
|   |-- .gitkeep
|   `-- sentilare_model/
|       `-- .gitkeep
|-- utils/
|   |-- databuilder.py
|   |-- metric.py
|   `-- set_seed.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Data And Checkpoints

Large files are not included in this repository.

The repository keeps the required runtime folders with `.gitkeep` files. Large data and checkpoints are ignored by git and must be placed manually.

Place the processed multimodal dataset pickle files under:

```text
dataset/
```

For the default MOSI setting, put the processed file here:

```text
dataset/unaligned_504.pkl
```

If you use other processed splits, pass the path through `--data_path`, for example:

```text
dataset/unaligned_3921.pkl
dataset/MOunaligned_504mo.pkl
```

Place the SentiLARE pretrained checkpoint files under:

```text
pretrained_model/sentilare_model/
```

The directory must contain the HuggingFace-style model files required by `from_pretrained`, at minimum:

```text
pretrained_model/sentilare_model/config.json
pretrained_model/sentilare_model/pytorch_model.bin
pretrained_model/sentilare_model/vocab.json
pretrained_model/sentilare_model/merges.txt
pretrained_model/sentilare_model/tokenizer_config.json
pretrained_model/sentilare_model/special_tokens_map.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

Run the default configuration:

```bash
python train.py
```

Run with explicit paths:

```bash
python train.py \
  --data_path ./dataset/unaligned_504.pkl \
  --model_name_or_path ./pretrained_model/sentilare_model/
```

Common arguments:

```bash
python train.py \
  --dataset mosi \
  --seed 96 \
  --n_epochs 25 \
  --learning_rate 6e-5 \
  --train_batch_size 128
```

## Citation

If this code is useful for your research, please cite the corresponding SCEF paper.

```bibtex
@article{scef,
  title   = {Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration Framework},
  author  = {Anonymous},
  journal = {TBD},
  year    = {2026}
}
```
