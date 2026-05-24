# News Topic Classifier Using BERT

**DevelopersHub Corporation — AI/ML Engineering Internship**

## Objective
Fine-tune a BERT transformer model to automatically classify news headlines into 4 topic categories using the AG News dataset from HuggingFace.

## Categories
| Label | Category |
|-------|----------|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

## Dataset
- **Name:** AG News (via HuggingFace Datasets)
- **Train samples used:** 8,000 (subset of 120,000)
- **Test samples used:** 1,000 (subset of 7,600)
- **Class distribution:** Perfectly balanced — 30,000 per class in full dataset

## Approach
1. Loaded AG News dataset via HuggingFace `datasets` library
2. Tokenized headlines using `BertTokenizer` with `max_length=128`
3. Fine-tuned `bert-base-uncased` using `BertForSequenceClassification`
4. Trained for 3 epochs using HuggingFace `Trainer` API on Google Colab (T4 GPU)
5. Evaluated using Accuracy and Weighted F1-score
6. Deployed via Streamlit for live headline classification

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 91.4% |
| F1-Score (Weighted) | 0.9141 |
| Eval Loss | 0.2877 |

## Project Structure
```
task1-bert-news-classifier/
├── notebook/
│   └── exploration.ipynb     # Full training and evaluation notebook
├── src/
│   ├── train.py              # Standalone training script
│   └── predict.py            # Inference script
├── app/
│   └── app.py                # Streamlit frontend
├── models/
│   └── bert-news/            # Saved model and tokenizer weights
│       ├── config.json
│       ├── tokenizer_config.json
│       ├── vocab.txt
│       └── model.safetensors
├── requirements.txt
└── README.md
```

## Setup & Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd task1-bert-news-classifier

# Install dependencies
pip install -r requirements.txt
```

## Run the Streamlit App

```bash
streamlit run app/app.py
```

Then open `http://localhost:8501` in your browser, paste any news headline
and get an instant category prediction with confidence scores.

## Run Inference via Script

```bash
python src/predict.py
```

## Run Training from Scratch

```bash
python src/train.py
```

> Note: Training on CPU is not recommended. Use Google Colab with a T4 GPU
> for best results (~5 minutes training time).

## Model Weights
Model weights are not included in this repository due to file size.
To use the app:
- Run `python src/train.py` to train from scratch (GPU recommended)

## Key Learnings
- How BERT uses bidirectional self-attention to understand full sentence context
- Tokenization with WordPiece — how text becomes `input_ids` and `attention_mask`
- Fine-tuning a pre-trained transformer on a downstream classification task
- Using the `[CLS]` token as a sentence-level representation for classification
- Evaluating NLP models using accuracy, F1-score, and confusion matrices
- GPU-accelerated training on Google Colab (T4 GPU)

## Technologies Used
- Python 3.10
- HuggingFace Transformers
- HuggingFace Datasets
- PyTorch
- Scikit-learn
- Streamlit
- Google Colab (T4 GPU)