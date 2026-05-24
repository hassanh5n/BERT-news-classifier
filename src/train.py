import os
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score
import joblib

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME   = "bert-base-uncased"
SAVE_PATH    = "models/bert-news"
NUM_LABELS   = 4
MAX_LENGTH   = 128
TRAIN_SIZE   = 8000
TEST_SIZE    = 1000
EPOCHS       = 3
BATCH_SIZE   = 16
SEED         = 42

# ── Load Dataset ─────────────────────────────────────────────────────────────
print("Loading AG News dataset...")
dataset = load_dataset("ag_news")

# ── Tokenizer ────────────────────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=MAX_LENGTH,
        padding='max_length'
    )

print("Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
tokenized_dataset.set_format(
    type='torch',
    columns=['input_ids', 'attention_mask', 'labels']
)

# ── Subset ───────────────────────────────────────────────────────────────────
small_dataset = DatasetDict({
    'train': tokenized_dataset['train'].shuffle(seed=SEED).select(range(TRAIN_SIZE)),
    'test':  tokenized_dataset['test'].shuffle(seed=SEED).select(range(TEST_SIZE))
})
print(f"Train samples : {len(small_dataset['train'])}")
print(f"Test samples  : {len(small_dataset['test'])}")

# ── Model ─────────────────────────────────────────────────────────────────────
print("Loading model...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1  = f1_score(labels, predictions, average='weighted')
    return {
        'accuracy': round(acc, 4),
        'f1':       round(f1,  4)
    }

# ── Training Args ─────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = SAVE_PATH,
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = 32,
    warmup_steps                = 200,
    weight_decay                = 0.01,
    logging_dir                 = './logs',
    logging_steps               = 50,
    eval_strategy               = 'epoch',
    save_strategy               = 'epoch',
    load_best_model_at_end      = True,
    metric_for_best_model       = 'accuracy',
    fp16                        = False
)

# ── Trainer ───────────────────────────────────────────────────────────────────
trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = small_dataset['train'],
    eval_dataset    = small_dataset['test'],
    compute_metrics = compute_metrics
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\nStarting training...")
trainer.train()

# ── Evaluate ──────────────────────────────────────────────────────────────────
print("\n=== Final Evaluation ===")
results = trainer.evaluate()
for k, v in results.items():
    print(f"{k}: {v}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(SAVE_PATH, exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"\nModel saved to {SAVE_PATH}")