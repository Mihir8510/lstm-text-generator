# Generative AI with LSTM - Text Generation

## Project Overview

This project implements a text generation system using an LSTM (Long Short-Term Memory) neural network.

The model is trained on Shakespeare's text dataset and generates new text based on a given seed input.

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Scikit-learn
* LSTM
* NLP

## Dataset

The project uses the Shakespeare text dataset.

Dataset Link:

https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt

The dataset is stored in:

`data/shakespeare.txt`

## Data Preprocessing

The following steps are performed:

1. Convert text to lowercase.
2. Remove punctuation and special characters.
3. Tokenize the text into words.
4. Convert words into numerical token IDs.
5. Create input and output sequences.
6. Split data into training and validation sets.

## Model Architecture

The LSTM model consists of:

* Embedding Layer
* LSTM Layer with 150 units
* Dense Layer with Softmax activation

The model uses:

* Optimizer: Adam
* Loss Function: Categorical Crossentropy
* Metric: Accuracy

## Model Training

The dataset was divided into:

* Training Samples: 8,104
* Validation Samples: 2,026

Early stopping and model checkpointing were used during training.

The trained models are saved in the `models` folder.

## Text Generation

The trained model generates new text by predicting the next word iteratively from a given seed text.

### Sample Output 1

**Seed:** `first citizen`

**Generated Text:**

`first citizen you thou i him would let you who sacred sort behold as my an you thy law yet i no`

### Sample Output 2

**Seed:** `to be or not`

**Generated Text:**

`to be or not he court i umpire which vi flourish is to beauty like i i hours and all to antigonus even they`

### Sample Output 3

**Seed:** `the king`

**Generated Text:**

`the king the stricture he king lords what autolycus sincerity not know true why hiss and imprison for single of of one`

## Project Structure

```text
lstm_text_generator/
│
├── data/
│   └── shakespeare.txt
│
├── models/
│   ├── best_model.keras
│   └── final_model.keras
│
├── train.py
├── generate.py
├── requirements.txt
└── README.md
```

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python train.py
```

### Generate Text

```bash
python generate.py
```

## Conclusion

This project demonstrates text generation using an LSTM neural network. The model learns patterns from Shakespeare's text and generates new text based on different seed inputs.
