"""
app.py
--------
FRONTEND of the mini project, built with Streamlit.

Loads the LSTM model trained by train_model.py and lets the user generate
new motivational text interactively. Also includes a small analytics panel
built with pandas/numpy to visualize generation history.

Run with:
    streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_DIR = "model"

st.set_page_config(page_title="AI Quote Generator", page_icon="✨", layout="centered")


# ---------------------------------------------------------------------------
# Load model + tokenizer (cached so it only loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model(os.path.join(MODEL_DIR, "quote_generator.keras"))
    with open(os.path.join(MODEL_DIR, "tokenizer.pickle"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "meta.pickle"), "rb") as f:
        meta = pickle.load(f)
    return model, tokenizer, meta


def sample_with_temperature(preds, temperature=1.0):
    """
    Controls randomness/creativity of generation.
    Lower temperature -> safer, more predictable text.
    Higher temperature -> more random, creative text.
    """
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probabilities = np.random.multinomial(1, preds, 1)
    return int(np.argmax(probabilities))


def generate_text(seed_text, next_words, model, tokenizer, max_seq_len, temperature):
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    result = seed_text
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([result])[0]
        token_list = pad_sequences([token_list], maxlen=max_seq_len - 1, padding="pre")
        predicted_probs = model.predict(token_list, verbose=0)[0]
        predicted_index = sample_with_temperature(predicted_probs, temperature)
        next_word = index_to_word.get(predicted_index, "")
        if not next_word:
            break
        result += " " + next_word
    return result


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Generation Settings")
next_words = st.sidebar.slider("Number of words to generate", 5, 60, 20)
temperature = st.sidebar.slider("Creativity (temperature)", 0.2, 1.5, 0.8, 0.1)
st.sidebar.markdown("---")
st.sidebar.info(
    "This app uses a word-level LSTM neural network built with TensorFlow/Keras, "
    "trained from scratch on a corpus of motivational sentences, to generate "
    "brand-new text based on your starting phrase."
)

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("✨ AI Quote Generator")
st.write(
    "A mini Generative AI project — enter a starting phrase and an LSTM "
    "language model will continue it, word by word."
)

if "history" not in st.session_state:
    st.session_state.history = []

model_exists = os.path.exists(os.path.join(MODEL_DIR, "quote_generator.keras"))

if not model_exists:
    st.error(
        "No trained model found.\n\n"
        "Please run `python train_model.py` first to train and save the model, "
        "then restart this app with `streamlit run app.py`."
    )
else:
    model, tokenizer, meta = load_artifacts()
    max_seq_len = meta["max_seq_len"]

    seed_text = st.text_input("Enter a starting phrase:", value="success is")

    col1, col2 = st.columns([1, 1])
    generate_clicked = col1.button("🚀 Generate")
    clear_clicked = col2.button("🗑️ Clear history")

    if clear_clicked:
        st.session_state.history = []

    if generate_clicked and seed_text.strip():
        with st.spinner("Generating..."):
            output = generate_text(
                seed_text, next_words, model, tokenizer, max_seq_len, temperature
            )
        st.success("Generated text:")
        st.markdown(f"> {output}")
        st.session_state.history.append(
            {
                "seed": seed_text,
                "output": output,
                "temperature": temperature,
                "words_requested": next_words,
            }
        )

    # -----------------------------------------------------------------
    # Analytics panel (pandas + numpy + Streamlit native charts)
    # -----------------------------------------------------------------
    if st.session_state.history:
        st.markdown("---")
        st.subheader("📜 Generation History")
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)

        st.subheader("📊 Output Length per Generation")
        hist_df["output_len"] = hist_df["output"].apply(lambda x: len(x.split()))
        st.bar_chart(hist_df["output_len"])

        st.subheader("🔠 Top Words Used So Far")
        all_words = " ".join(hist_df["output"]).lower().split()
        word_freq = pd.Series(all_words).value_counts().head(10)
        st.bar_chart(word_freq)

        csv_data = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download history as CSV", csv_data, "generation_history.csv", "text/csv"
        )

st.markdown("---")
st.caption(
    "Mini Project | TensorFlow (LSTM model) + Streamlit (frontend) + "
    "NumPy & Pandas (data handling and analytics)"
)
