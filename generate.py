import re
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences


# ==========================================
# 1. Load Dataset
# ==========================================

with open("data/shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()


# ==========================================
# 2. Preprocess Text
# ==========================================

text = text.lower()

text = re.sub(r"[^a-zA-Z\s]", "", text)


# ==========================================
# 3. Create Tokenizer
# ==========================================

tokenizer = Tokenizer()

tokenizer.fit_on_texts([text])


# ==========================================
# 4. Load Trained Model
# ==========================================

model = load_model("models/best_model.keras")


# ==========================================
# 5. Temperature Sampling
# ==========================================

def sample_prediction(predictions, temperature=0.8):

    predictions = np.asarray(predictions).astype("float64")

    # Avoid log(0)
    predictions = np.log(predictions + 1e-8) / temperature

    # Convert to probabilities
    exp_predictions = np.exp(predictions)

    probabilities = exp_predictions / np.sum(exp_predictions)

    # Randomly select a word
    return np.random.choice(
        len(probabilities),
        p=probabilities
    )


# ==========================================
# 6. Generate Text
# ==========================================

def generate_text(seed_text, next_words, temperature=0.8):

    for _ in range(next_words):

        # Convert text to tokens
        token_list = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        # Keep last 20 words
        token_list = token_list[-20:]

        # Pad sequence
        token_list = pad_sequences(
            [token_list],
            maxlen=20,
            padding="pre"
        )

        # Predict next word
        predictions = model.predict(
            token_list,
            verbose=0
        )[0]

        # Select word using temperature sampling
        predicted_word_index = sample_prediction(
            predictions,
            temperature
        )

        # Find predicted word
        output_word = ""

        for word, index in tokenizer.word_index.items():

            if index == predicted_word_index:
                output_word = word
                break

        # Add predicted word
        if output_word:
            seed_text += " " + output_word

    return seed_text


# ==========================================
# 7. Generate Multiple Examples
# ==========================================

seeds = [
    "first citizen",
    "to be or not",
    "the king"
]


for seed in seeds:

    generated_text = generate_text(
        seed,
        next_words=20,
        temperature=0.8
    )

    print("\n" + "=" * 60)

    print("Seed:", seed)

    print("Generated Text:")

    print(generated_text)