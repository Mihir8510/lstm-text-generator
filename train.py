import re
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences


# ==========================================
# 1. Load Shakespeare Dataset
# ==========================================

with open("data/shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Original text length:", len(text))


# ==========================================
# 2. Convert Text to Lowercase
# ==========================================

text = text.lower()


# ==========================================
# 3. Remove Punctuation
# ==========================================

text = re.sub(r"[^a-zA-Z\s]", "", text)

print("\nPreprocessed text sample:")
print(text[:500])


# ==========================================
# 4. Tokenization
# ==========================================

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

print("\nTotal unique words:", total_words)


# ==========================================
# 5. Convert Text into Word Tokens
# ==========================================

token_list = tokenizer.texts_to_sequences([text])[0]

print("\nFirst 20 token IDs:")
print(token_list[:20])


# ==========================================
# 6. Create Fixed-Length Input Sequences
# ==========================================

sequence_length = 30

input_sequences = []

# Use chunks instead of creating every possible sequence
for i in range(0, len(token_list) - sequence_length, sequence_length):

    sequence = token_list[i:i + sequence_length + 1]

    input_sequences.append(sequence)

print("\nTotal input sequences:", len(input_sequences))


# ==========================================
# 7. Convert to NumPy Array
# ==========================================

input_sequences = np.array(input_sequences)

print("Input sequences shape:", input_sequences.shape)


# ==========================================
# 8. Create X and Y
# ==========================================

X = input_sequences[:, :-1]

y = input_sequences[:, -1]

print("X shape:", X.shape)

print("Y shape:", y.shape)


# ==========================================
# 9. Show Example
# ==========================================

print("\nExample input sequence:")
print(X[0])

print("\nExample target word ID:")
print(y[0])

# ==========================================
# 10. Train Test Split
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

# ==========================================
# 11. One Hot Encoding
# ==========================================

y_train = to_categorical(y_train, num_classes=total_words)
y_val = to_categorical(y_val, num_classes=total_words)

print("y_train shape:", y_train.shape)

# ==========================================
# 12. Build LSTM Model
# ==========================================

model = Sequential()

model.add(
    Embedding(
        input_dim=total_words,
        output_dim=100,
        input_length=20
    )
)

model.add(
    LSTM(256)
)

model.add(
    Dense(total_words, activation="softmax")
)

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 13. Train the LSTM Model
# ==========================================

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Build the model before showing summary
model.build(input_shape=(None, 20))

model.summary()


# ==========================================
# 14. Early Stopping
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# ==========================================
# 15. Save Best Model
# ==========================================

checkpoint = ModelCheckpoint(
    "models/improved_best_model.keras",
    monitor="val_loss",
    save_best_only=True
)


# ==========================================
# 16. Train Model
# ==========================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=64,
    callbacks=[early_stopping, checkpoint]
)


# ==========================================
# 17. Save Final Model
# ==========================================

model.save("models/improved_model.keras")
print("\nModel training completed!")
print("Model saved successfully.")