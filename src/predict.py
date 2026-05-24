import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_PATH = "models/bert-news"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

def load_model():
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

def predict(text, tokenizer, model):
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128,
        padding='max_length'
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    probabilities = torch.softmax(logits, dim=-1).squeeze()
    predicted_class = torch.argmax(probabilities).item()

    return {
        "label": LABEL_NAMES[predicted_class],
        "confidence": round(probabilities[predicted_class].item(), 4),
        "all_scores": {
            LABEL_NAMES[i]: round(probabilities[i].item(), 4)
            for i in range(len(LABEL_NAMES))
        }
    }

if __name__ == "__main__":
    tokenizer, model = load_model()
    test_headlines = [
        "NASA launches new telescope to study distant galaxies",
        "Arsenal wins Premier League title",
        "Federal Reserve raises interest rates again",
        "UN Security Council meets over conflict in Middle East"
    ]
    for headline in test_headlines:
        result = predict(headline, tokenizer, model)
        print(f"\nHeadline: {headline}")
        print(f"Predicted: {result['label']} ({result['confidence']*100:.1f}% confidence)")
        print(f"All scores: {result['all_scores']}")