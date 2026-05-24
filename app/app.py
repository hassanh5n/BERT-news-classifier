import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

MODEL_PATH = "models/bert-news"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

LABEL_COLORS = {
    "World":    "#3B82F6",   # blue
    "Sports":   "#22C55E",   # green
    "Business": "#F59E0B",   # amber
    "Sci/Tech": "#A855F7"    # purple
}

LABEL_EMOJIS = {
    "World":    "🌍",
    "Sports":   "⚽",
    "Business": "💼",
    "Sci/Tech": "🔬"
}

@st.cache_resource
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
        probabilities = torch.softmax(outputs.logits, dim=-1).squeeze()

    predicted_class = torch.argmax(probabilities).item()
    return {
        "label": LABEL_NAMES[predicted_class],
        "confidence": round(probabilities[predicted_class].item(), 4),
        "all_scores": {
            LABEL_NAMES[i]: round(probabilities[i].item(), 4)
            for i in range(len(LABEL_NAMES))
        }
    }

# --- UI ---
st.set_page_config(page_title="News Classifier", page_icon="📰", layout="centered")
st.title("  News Topic Classifier")
st.markdown("fine-tuned **BERT** — paste any news headline below.")
st.divider()

tokenizer, model = load_model()

headline = st.text_area(
    "Enter a news headline:",
    placeholder="e.g. NASA launches new telescope to study distant galaxies",
    height=100
)

if st.button("Classify", use_container_width=True):
    if headline.strip() == "":
        st.warning("Please enter a headline first.")
    else:
        with st.spinner("Classifying..."):
            result = predict(headline, tokenizer, model)

        label   = result['label']
        conf    = result['confidence']
        scores  = result['all_scores']
        color   = LABEL_COLORS[label]
        emoji   = LABEL_EMOJIS[label]

        st.markdown(f"""
        <div style='background-color:{color}22; border-left: 5px solid {color};
                    padding: 16px; border-radius: 8px; margin-top: 12px;'>
            <h2 style='color:{color}; margin:0'>{emoji} {label}</h2>
            <p style='margin:4px 0 0 0; color:gray'>Confidence: {conf*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Score Breakdown")
        for lbl, score in sorted(scores.items(), key=lambda x: -x[1]):
            st.progress(score, text=f"{LABEL_EMOJIS[lbl]} {lbl}: {score*100:.1f}%")