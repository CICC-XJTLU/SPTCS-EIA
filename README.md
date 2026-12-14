<div align="center">

# SCEF

PyTorch implementation of **Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration Framework (SCEF)** for multimodal sentiment analysis.

The corresponding paper has been published in **IEEE Transactions on Affective Computing (TAFFC)**.

[![TAFFC 2026](https://img.shields.io/badge/TAFFC-2026-00629B?style=flat-square&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11662382)
[![Python 3.10.12](https://img.shields.io/badge/Python-3.10.12-3776AB?style=flat-square&logo=python&logoColor=white)](#requirements)
[![PyTorch 2.7.0 (cu128)](https://img.shields.io/badge/PyTorch-2.7.0%20%28cu128%29-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#requirements)
[![CUDA Runtime 12.8](https://img.shields.io/badge/CUDA%20Runtime-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](#requirements)

[Framework](#framework) · [Requirements](#requirements) · [Data](#data) · [Pretrained Model](#pretrained-model) · [Run](#run) · [Arguments](#arguments) · [Project Structure](#project-structure) · [Citation](#citation)

</div>

## Framework

<img width="100%" alt="SCEF_fixed" src="https://github.com/user-attachments/assets/78a9f4eb-46f7-4a2a-8a0a-b4fceab2227d" />

SCEF predicts sentiment from text, audio, and visual modalities. The model contains:

- **SCPS** for Semantic Causal Purification and Stabilization of textual representations.
- **CTHE** for Causal Time-Frequency Heterogeneous Enhancement of acoustic and visual representations.
- **ERA** for Energy-Inspired Recalibration and Arbitration during multimodal fusion.

## Requirements

The recommended environment is:

- **Python 3.10.12**
- **PyTorch 2.7.0 (cu128)**
- **CUDA Runtime 12.8**
- **NVIDIA GeForce RTX 5090, 32 GB VRAM**

**Install dependencies:**

```bash
pip install -r requirements.txt
```

## Data

Processed **MOSI and MOSEI** pickle files can be downloaded from:

- <https://drive.google.com/drive/folders/1_u1Vt0_4g0RLoQbdslBwAdMslEdW1avI?usp=sharing>

Chinese **CH-SIMS** files can be downloaded from:

- <https://thuiar.github.io/sims.github.io/chsims>
- <https://drive.google.com/drive/folders/1oplJ15kdS_OK0wHXycI8p77jnmwAHhbG?usp=sharing>

**Generate GMM-based processed pickle files:**

```bash
cd dataset
python preprocess_english_gmm.py
python preprocess_chinese_gmm.py
```

<details>
<summary><strong>The language preprocessing resources are:</strong></summary>

- Stanza pretrained models: https://stanfordnlp.github.io/stanza/download_models.html
- Stanza available model list: https://stanfordnlp.github.io/stanza/available_models.html
- SentiWordNet for English sentiment polarity: https://github.com/aesuli/sentiwordnet
- NLTK SentiWordNet interface: https://www.nltk.org/api/nltk.corpus.reader.sentiwordnet.html
- NTUSD for Chinese sentiment polarity: https://github.com/ntunlplab/NTUSD

For **English preprocessing**, prepare the required NLTK corpora:

```python
import nltk
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("sentiwordnet")
```

For **Chinese preprocessing**, place NTUSD-style lexicon files here:

```text
dataset/1/positive.txt
dataset/1/negative.txt
```

</details>

## Pretrained Model

**English experiments** use the **RoBERTa-based SentiLARE** encoder. Download the SentiLARE files from:

- <https://drive.google.com/file/d/1onz0ds0CchBRFcSc_AkTLH_AZX_iNTjO/view?usp=share_link>

Put the English encoder files under:

```text
pretrained_model/sentilare_roberta/
```

**Required files:**

```text
config.json
pytorch_model.bin
vocab.json
merges.txt
tokenizer_config.json
special_tokens_map.json
```

---

**Chinese experiments** use the **BERT-based SentiLARE** encoder. Prepare a BERT-compatible Chinese checkpoint from:

- <https://huggingface.co/google-bert/bert-base-chinese>

Put the Chinese encoder files under:

```text
pretrained_model/sentilare_bert/
```

**Required files:**

```text
config.json
pytorch_model.bin
vocab.txt
```

## Run

**Default training:**

```bash
python train.py
```

**Training with explicit paths:**

```bash
python train.py --data_path ./dataset/unaligned_504.pkl --model_name_or_path ./pretrained_model/sentilare_roberta/
```

**Common MOSI setting:**

```bash
python train.py --dataset mosi --seed 96 --n_epochs 25 --learning_rate 6e-5 --train_batch_size 128
```

**MOSEI example:**

```bash
python train.py --dataset mosei --data_path ./dataset/MOunaligned_504mo.pkl --model_name_or_path ./pretrained_model/sentilare_roberta/
```

**Chinese setting:**

```bash
python train.py --data_path ./dataset/unaligned_3921.pkl --model_name_or_path ./pretrained_model/sentilare_bert/
```

## Arguments

Important arguments in `train.py`:

<table>
  <tr><td><code>--dataset</code>:</td><td><code>mosi</code> or <code>mosei</code>.</td></tr>
  <tr><td><code>--data_path</code>:</td><td>path to the processed multimodal pickle file.</td></tr>
  <tr><td><code>--model_name_or_path</code>:</td><td>path to the SentiLARE pretrained model directory.</td></tr>
  <tr><td><code>--seed</code>:</td><td>random seed.</td></tr>
  <tr><td><code>--n_epochs</code>:</td><td>number of training epochs.</td></tr>
  <tr><td><code>--learning_rate</code>:</td><td>learning rate.</td></tr>
  <tr><td><code>--train_batch_size</code>:</td><td>training batch size.</td></tr>
  <tr><td><code>--use_wandb</code>:</td><td>enable Weights &amp; Biases logging.</td></tr>
</table>

## Project Structure

```text
.
|-- train.py
|-- dataset/
|   |-- preprocess_english_gmm.py
|   |-- preprocess_chinese_gmm.py
|   |-- unaligned_504.pkl
|   |-- MOunaligned_504mo.pkl
|   |-- unaligned_3921.pkl
|   |-- 1/
|   |   |-- positive.txt
|   |   `-- negative.txt
|   `-- stanza_resources/
|       |-- en/
|       `-- zh/
|-- networks/
|   |-- __init__.py
|   `-- SentiLARE/
|       |-- __init__.py
|       |-- modeling_sentilr.py
|       `-- modeling_sentilr_roberta.py
|-- pretrained_model/
|   |-- sentilare_roberta/
|   |   |-- config.json
|   |   |-- pytorch_model.bin
|   |   |-- vocab.json
|   |   |-- merges.txt
|   |   |-- tokenizer_config.json
|   |   `-- special_tokens_map.json
|   `-- sentilare_bert/
|       |-- config.json
|       |-- pytorch_model.bin
|       `-- vocab.txt
|-- utils/
|   |-- databuilder.py
|   |-- metric.py
|   `-- set_seed.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Citation

If you find this work or code useful, please cite our paper:

> M. Zhu, Y. Pan, Z. Li, Y. Wang, D. Wu, K. Wang, and Z. Xu, “Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration for Multimodal Sentiment Analysis,” *IEEE Transactions on Affective Computing*, 2026.

```bibtex
@article{zhu2026semantic,
  author  = {Minghui Zhu and Yushan Pan and Zuhe Li and Yihong Wang and Di Wu and Kaiwei Wang and Zhijie Xu},
  title   = {Semantic Purification and Time-Causal Stabilization with Energy-Inspired Arbitration for Multimodal Sentiment Analysis},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026}
}
```

**Paper:** <https://ieeexplore.ieee.org/document/11662382>
