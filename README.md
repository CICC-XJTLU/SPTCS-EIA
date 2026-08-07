# SCEF

PyTorch implementation of **Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration Framework (SCEF)** for multimodal sentiment analysis.

## Framework

SCEF predicts sentiment from text, audio, and visual modalities. The model contains:

- **SCPS** for Semantic Causal Purification and Stabilization of textual representations.
- **CTHE** for Causal Time-Frequency Heterogeneous Enhancement of acoustic and visual representations.
- **ERA** for Energy-Inspired Recalibration and Arbitration during multimodal fusion.

The training script reports epoch-level training and testing metrics. It does not save checkpoints or select the best epoch according to test-set performance.

## Requirements

The recommended environment is:

- Python 3.8
- CUDA-enabled GPU
- PyTorch 1.8.1
- torchvision 0.9.1

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data

Processed MOSI and MOSEI pickle files can be downloaded from:

```text
https://drive.google.com/drive/folders/1_u1Vt0_4g0RLoQbdslBwAdMslEdW1avI?usp=sharing
```

Put the dataset files under:

```text
dataset/
```

The default training command expects:

```text
dataset/unaligned_504.pkl
```

Other processed files can also be used by passing `--data_path`, for example:

```text
dataset/unaligned_3921.pkl
dataset/MOunaligned_504mo.pkl
```

Each pickle file should contain `train`, `dev`, and `test` splits.

The repository also provides GMM-based preprocessing scripts:

```bash
cd dataset
python preprocess_english_gmm.py
python preprocess_chinese_gmm.py
```

`preprocess_english_gmm.py` reads `unaligned_50.pkl` and writes `MOunaligned_504mo.pkl`.

`preprocess_chinese_gmm.py` reads `unaligned_39.pkl` and writes `unaligned_3921.pkl`. For Chinese preprocessing, put `positive.txt` and `negative.txt` under `dataset/1/`.

The Stanza resource directories used by the scripts are:

```text
dataset/stanza_resources/en/
dataset/stanza_resources/zh/
```

## Pretrained Model

Download the SentiLARE pretrained files from:

```text
https://drive.google.com/file/d/1onz0ds0CchBRFcSc_AkTLH_AZX_iNTjO/view?usp=share_link
```

Put all files under:

```text
pretrained_model/sentilare_model/
```

The directory should contain the model and tokenizer files required by `from_pretrained`, including:

```text
config.json
pytorch_model.bin
vocab.json
merges.txt
tokenizer_config.json
special_tokens_map.json
```

If the pretrained model is BERT-based, `vocab.txt` is required instead of the RoBERTa tokenizer files.

## Project Structure

```text
.
|-- train.py
|-- dataset/
|   |-- .gitkeep
|   |-- preprocess_english_gmm.py
|   `-- preprocess_chinese_gmm.py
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
|-- requirement.txt
|-- .gitignore
`-- README.md
```

## Run

Default training:

```bash
python train.py
```

Training with explicit paths:

```bash
python train.py --data_path ./dataset/unaligned_504.pkl --model_name_or_path ./pretrained_model/sentilare_model/
```

Common MOSI setting:

```bash
python train.py --dataset mosi --seed 96 --n_epochs 25 --learning_rate 6e-5 --train_batch_size 128
```

MOSEI example:

```bash
python train.py --dataset mosei --data_path ./dataset/unaligned_3921.pkl --model_name_or_path ./pretrained_model/sentilare_model/
```

## Arguments

Important arguments in `train.py`:

- `--dataset`: `mosi` or `mosei`.
- `--data_path`: path to the processed multimodal pickle file.
- `--model_name_or_path`: path to the SentiLARE pretrained model directory.
- `--seed`: random seed.
- `--n_epochs`: number of training epochs.
- `--learning_rate`: learning rate.
- `--train_batch_size`: training batch size.
- `--use_wandb`: enable Weights & Biases logging.

## Citation

If this code is useful for your research, please cite the corresponding SCEF paper after publication.
