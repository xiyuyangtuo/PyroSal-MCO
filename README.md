# PyroSal-MCO: Deep Learning-Guided Discovery of Thermotolerant and Halotolerant Multicopper Oxidases for 1-Naphthol Transformation.


# Deep Learning-Based Screening of Multicopper Oxidases

A deep learning framework for the identification and screening of multicopper oxidases (MCOs), integrating ESM-1b protein sequence representations, classification prediction, and model interpretability analysis.

The framework supports the screening of laccases with potential thermophilic and halophilic properties from large-scale protein sequence databases.

## 1. Project Overview

The workflow consists of three major modules:

- **Model training:** Training a three-class classifier using ESM-1b protein sequence embeddings.
- **Sequence prediction:** High-throughput screening of candidate protein sequences using a trained model.
- **Model interpretation:** Residue-level feature attribution using Integrated Gradients (IG).

## 2. Project Structure

```text
.
├── best_script/
│   ├── train_cls.py
│   ├── predict_cls.py
│   └── interpret_laccase.py
├── scripts/
│   └── predict_cls.py
├── data/
│   ├── train/
│   ├── tem/
│   └── salt/
├── ckpt/
│   └── cls/
│       └── best_model.pth
├── py_environment.yml
├── amber_environment.yml
├── train.sh
└── README.md
```

## 3. Environment Setup

### 3.1. Model Training Environment

Create the Conda environment:

```bash
conda env create -f py_environment.yml
```

### 3.2. Molecular Dynamics Environment

For subsequent molecular dynamics simulations, create the Amber environment:

```bash
conda env create -f amber_environment.yml
```

### 3.3. Pretrained Protein Language Model

Download the pretrained ESM-1b model:

- Model: `esm1b_t33_650M_UR50S`
- Checkpoint: `esm1b_t33_650M_UR50S.pt`

Specify the local checkpoint path using the `--model_path` argument.

## 4. Model Training

The classifier is trained using positive protein sequences from thermophilic and halophilic datasets, together with unlabeled sequences.

### Training command

```bash
python best_script/train_cls.py \
  --unlabeled data/train/unable/negative_train_remaining.fasta \
  --train_pos1 data/tem/train/split0/lac_train_pos.fasta \
  --train_pos2 data/salt/train/split0/lac_train_pos.fasta \
  --val_pos1 data/tem/train/split0/lac_val_pos.fasta \
  --val_pos2 data/salt/train/split0/lac_val_pos.fasta \
  --test_pos1 data/tem/train/split0/lac_test_pos.fasta \
  --test_pos2 data/salt/train/split0/lac_test_pos.fasta \
  --model_path /path/to/esm1b_t33_650M_UR50S.pt \
  --batch_size 16 \
  --output_dim 3 \
  --epochs 30 \
  --last_layers 2 \
  --num_blocks 1 \
  --lr 3e-5 \
  --accum_steps 4 \
  --use_cls_token \
  --cls_weight 0.7 \
  --patience 3 \
  --save_path ./ckpt/cls
```

### Training parameters

| Parameter | Description | Default configuration |
|---|---|---|
| `--batch_size` | Training batch size | 16 |
| `--output_dim` | Number of output classes | 3 |
| `--epochs` | Maximum training epochs | 30 |
| `--last_layers` | Number of final layers used | 2 |
| `--num_blocks` | Number of model blocks | 1 |
| `--lr` | Learning rate | 3 × 10⁻⁵ |
| `--accum_steps` | Gradient accumulation steps | 4 |
| `--use_cls_token` | Enable CLS token representation | Enabled |
| `--cls_weight` | CLS representation weight | 0.7 |
| `--patience` | Early stopping patience | 3 |
| `--save_path` | Model checkpoint directory | `./ckpt/cls` |

The trained model checkpoint is saved in the specified output directory.

## 5. Sequence Prediction

The trained classifier can be applied to protein sequences in FASTA format for high-throughput candidate screening.

### 5.1. Standard prediction

```bash
python scripts/predict_cls.py \
  --model_path /path/to/esm1b_t33_650M_UR50S.pt \
  --checkpoint_path checkpoints/final_model_cls.pth \
  --inference_data /path/to/cleaned_laccase.fasta \
  --output_csv ./results_hmmer_filter_ncbi/cls.csv \
  --batch_size 32 \
  --prob_threshold 0.9
```

### 5.2. High-confidence candidate screening

```bash
python best_script/predict_cls.py \
  --model_path /path/to/esm1b_t33_650M_UR50S.pt \
  --checkpoint_path ./ckpt/cls/best_model.pth \
  --inference_data /path/to/bidui.fasta \
  --output_csv ./out/predictions.csv \
  --output_dim 3 \
  --batch_size 16 \
  --prob_threshold 0.95
```

### Prediction parameters

| Parameter | Description |
|---|---|
| `--model_path` | Path to the pretrained ESM-1b checkpoint |
| `--checkpoint_path` | Path to the trained classifier |
| `--inference_data` | Input protein sequences in FASTA format |
| `--output_csv` | Output prediction results |
| `--output_dim` | Number of output classes |
| `--batch_size` | Inference batch size |
| `--prob_threshold` | Probability threshold for candidate screening |

### Recommended screening thresholds

| Probability threshold | Screening strategy |
|---|---|
| 0.80 | Broad candidate screening |
| 0.90 | High-confidence screening |
| 0.95 | Stringent candidate screening |

## 6. Model Interpretability

Integrated Gradients (IG) is used to evaluate residue-level contributions to model predictions and identify potentially important sequence features.

### Interpretation command

```bash
python best_script/interpret_laccase.py \
  --fasta /path/to/seq.fasta \
  --checkpoint ./ckpt/cls/best_model.pth \
  --model_path /path/to/esm1b_t33_650M_UR50S.pt \
  --output_dir ./ckpt/seq \
  --max_sequences 15 \
  --ig_steps 16 \
  --top_k 20 \
  --output_dim 3 \
  --positive_class 2
```

### Interpretation parameters

| Parameter | Description | Configuration |
|---|---|---|
| `--fasta` | Input protein sequences | FASTA file |
| `--checkpoint` | Trained classifier checkpoint | `best_model.pth` |
| `--output_dir` | Interpretation output directory | `./ckpt/seq` |
| `--max_sequences` | Maximum number of sequences | 15 |
| `--ig_steps` | Number of IG integration steps | 16 |
| `--top_k` | Number of top-ranked residues | 20 |
| `--output_dim` | Number of output classes | 3 |
| `--positive_class` | Target class index | 2 |

The resulting residue-level attribution profiles can be used to investigate sequence features associated with model predictions.

## 7. Input Data Format

All protein sequences should be provided in FASTA format.

```fasta
>Sequence_001
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ
>Sequence_002
MAVDLGKTQKELKQLAEKLAEAGVE
```

For training, separate FASTA files are required for the training, validation, and test datasets.

## 8. Overall Workflow

```text
Protein Sequence Database
          |
          v
   Sequence Preprocessing
          |
          v
   ESM-1b Representation
          |
          v
   Deep Learning Classifier
          |
          v
   Probability-Based Screening
          |
          v
   Candidate MCO Sequences
          |
          v
   Model Interpretation
          |
          v
   Experimental Validation
```

## 9. Computational Requirements

- Linux operating system
- Python and Conda
- PyTorch
- CUDA-compatible GPU (recommended)
- Pretrained ESM-1b model

The batch size and gradient accumulation steps can be adjusted according to available GPU memory.

## 10. Notes

- Replace all placeholder paths with the corresponding local file paths.
- Ensure that the classifier architecture is consistent between training and prediction.
- The probability threshold can be adjusted according to screening requirements.
- Model predictions should be further validated through biochemical experiments.
- Residue-level attribution reflects model decision-making and does not independently establish catalytic function.

## 11. Citation

If you use this framework in your research, please cite the associated publication when available.

## 12. License

The license for this project will be specified in the repository's `LICENSE` file.
