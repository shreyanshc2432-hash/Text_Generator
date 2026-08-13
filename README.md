# ✨ AI Quote Generator — Generative AI Mini Project

A complete, self-contained Generative AI mini project:
a **word-level LSTM neural network** (built with **TensorFlow/Keras**) that learns
from a corpus of motivational sentences and generates brand-new text, served through
an interactive **Streamlit** frontend, with **NumPy** and **Pandas** handling data
processing and in-app analytics.

---

## 1. Project Structure

```
ai-quote-generator/
├── data/
│   └── corpus.txt            # Training text (150+ original sentences)
├── model/                    # Created after training (model + tokenizer)
│   ├── quote_generator.keras
│   ├── tokenizer.pickle
│   ├── meta.pickle
│   └── training_history.csv
├── train_model.py            # BACKEND: builds & trains the LSTM model
├── app.py                    # FRONTEND: Streamlit UI for generation
├── requirements.txt
└── README.md
```

## 2. How It Works (Architecture)

1. **Data preparation** — `corpus.txt` is tokenized into a vocabulary using Keras'
   `Tokenizer`. Each sentence is turned into multiple "n-gram" training examples,
   e.g. `"success is a choice"` becomes:
   - `[success, is] → a`
   - `[success, is, a] → choice`

   This is the classic **next-word prediction** framing used for language models.

2. **Model (Generative AI core)** — a `Sequential` Keras model:
   ```
   Embedding → Bidirectional LSTM(150) → Dropout → LSTM(100) → Dense → Dense(softmax)
   ```
   The embedding layer turns words into dense vectors, the LSTM layers learn
   sequential/contextual patterns in the sentences, and the final softmax layer
   predicts a probability distribution over the entire vocabulary for "what word
   comes next".

3. **Training** — `train_model.py` trains the model with categorical cross-entropy
   loss and the Adam optimizer, with early stopping. Training history (loss/accuracy
   per epoch) is saved as a CSV via Pandas for reporting/graphs.

4. **Generation (inference)** — given a seed phrase, the app repeatedly:
   - Converts the current text to tokens
   - Pads it to the expected input length
   - Predicts the next-word probability distribution
   - Samples a word using **temperature sampling** (controls creativity/randomness)
   - Appends it and repeats

5. **Frontend (Streamlit)** — lets the user type a seed phrase, choose output length
   and "creativity" (temperature), view generated text, and see live analytics
   (word-count charts, most frequent generated words) built with Pandas/NumPy.

## 3. Setup Instructions

### Step 1 — Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Train the model (backend)
```bash
python train_model.py
```
This trains the LSTM on `data/corpus.txt` and saves the model + tokenizer into
`model/`. On a normal laptop CPU this takes roughly 2–5 minutes (small corpus).
You only need to do this once (re-run it if you edit `corpus.txt`).

### Step 4 — Launch the app (frontend)
```bash
streamlit run app.py
```
This opens the app in your browser (usually `http://localhost:8501`).

## 4. Using the App

1. Type a starting phrase (e.g. `"success is"`, `"the future"`, `"never give up"`).
2. Adjust **Number of words to generate** and **Creativity (temperature)** in the
   sidebar.
3. Click **Generate** to produce new text.
4. Scroll down to see your generation **history table** and **analytics charts**
   (output length per generation, most frequently generated words), and optionally
   download the history as a CSV.

## 5. Customizing / Extending

- **Change the training data:** edit `data/corpus.txt` with your own sentences
  (poems, product descriptions, dialogue, song-style lines, etc.) and re-run
  `train_model.py`.
- **Improve quality:** add more training text, increase LSTM units, or train for
  more epochs (edit `train_model.py`).
- **Extend the project:** add a sentiment score for generated text using a simple
  rule-based/pandas approach, or add multiple genres of text to choose from in the
  sidebar — good ideas for the "future scope" section of your report.

## 6. Suggested Viva / Report Talking Points

- **Why LSTM?** LSTMs (Long Short-Term Memory networks) handle sequential data and
  can retain information across a sequence of words, better than a plain feed-forward
  network, making them well suited to language modeling on small datasets.
- **What is temperature sampling?** A technique to control the randomness of
  generated text — dividing the logits by a "temperature" value before sampling;
  low temperature → conservative/predictable, high temperature → more diverse/creative.
- **Why word-level and not character-level?** Word-level modeling produces more
  coherent, readable phrases with a small corpus and fewer training epochs, which is
  practical for a class project trained on a laptop CPU.
- **Role of each library:**
  - `TensorFlow/Keras` — defines and trains the neural network (the "Gen AI" core).
  - `NumPy` — numerical operations (padding arrays, probability sampling).
  - `Pandas` — structured data handling (training history, generation logs, analytics).
  - `Streamlit` — turns the Python script into an interactive web app (frontend).

## 7. Notes

- This is intentionally a **small-scale** Gen AI model appropriate for a mini
  project — it demonstrates the full pipeline (data → model → training → inference →
  UI) rather than aiming for large-scale text quality. For much higher quality
  generation you would need a far larger corpus and a much bigger model
  (e.g. a Transformer), which is a good direction to mention as "future scope".
