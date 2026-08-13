"""
train_model.py
----------------
BACKEND of the mini project.

Trains a word-level LSTM language model (a small Generative AI model) using
TensorFlow/Keras on a corpus of motivational sentences. The trained model
learns to predict the next word given a sequence of previous words, which
allows it to generate new, original text one word at a time.

Run this once, before starting the Streamlit frontend:
    python train_model.py

Outputs (saved inside the "model/" folder):
    - quote_generator.keras   -> trained neural network
    - tokenizer.pickle        -> word <-> integer vocabulary mapping
    - meta.pickle             -> metadata (max sequence length, vocab size)
    - training_history.csv    -> loss/accuracy per epoch (pandas DataFrame)
"""

import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

DATA_PATH = "data/corpus.txt"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_corpus(path):
    """Read the training corpus, one training sentence per line."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


def build_training_sequences(lines, tokenizer):
    """
    Convert each sentence into progressively growing n-gram sequences.
    Example: "success is a choice" ->
        [success, is]
        [success, is, a]
        [success, is, a, choice]
    This teaches the model to predict the NEXT word from previous words.
    """
    input_sequences = []
    for line in lines:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[: i + 1]
            input_sequences.append(n_gram_sequence)
    return input_sequences


def build_model(vocab_size, max_seq_len):
    model = Sequential(
        [
            Embedding(vocab_size, 100, input_length=max_seq_len - 1),
            Bidirectional(LSTM(150, return_sequences=True)),
            Dropout(0.2),
            LSTM(100),
            Dense(vocab_size // 2 + 1, activation="relu"),
            Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def main():
    print("Step 1/5: Loading corpus...")
    lines = load_corpus(DATA_PATH)
    print(f"  Loaded {len(lines)} training sentences.")

    print("Step 2/5: Building vocabulary (tokenizing text)...")
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(lines)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"  Vocabulary size: {vocab_size} unique words.")

    print("Step 3/5: Creating training sequences (numpy arrays)...")
    input_sequences = build_training_sequences(lines, tokenizer)
    max_seq_len = max(len(seq) for seq in input_sequences)
    input_sequences = pad_sequences(input_sequences, maxlen=max_seq_len, padding="pre")
    input_sequences = np.array(input_sequences)

    X = input_sequences[:, :-1]
    labels = input_sequences[:, -1]
    y = tf.keras.utils.to_categorical(labels, num_classes=vocab_size)
    print(f"  X shape: {X.shape}, y shape: {y.shape}")

    print("Step 4/5: Building and training the LSTM model...")
    model = build_model(vocab_size, max_seq_len)
    model.summary()

    early_stop = EarlyStopping(monitor="loss", patience=6, restore_best_weights=True)
    history = model.fit(X, y, epochs=120, batch_size=64, verbose=1, callbacks=[early_stop])

    print("Step 5/5: Saving model, tokenizer and training history...")
    model.save(os.path.join(MODEL_DIR, "quote_generator.keras"))

    with open(os.path.join(MODEL_DIR, "tokenizer.pickle"), "wb") as f:
        pickle.dump(tokenizer, f)

    meta = {"max_seq_len": max_seq_len, "vocab_size": vocab_size}
    with open(os.path.join(MODEL_DIR, "meta.pickle"), "wb") as f:
        pickle.dump(meta, f)

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(os.path.join(MODEL_DIR, "training_history.csv"), index=False)

    print("\nDone! Model and supporting files saved inside the 'model/' folder.")
    print("You can now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
