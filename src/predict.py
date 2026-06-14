from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb

MAX_FEATURES = 10000
MAX_LEN = 200

word_index = imdb.get_word_index()

model = load_model("artifacts/bilstm_model.keras")


def preprocess_text(text):
    words = text.lower().split()

    encoded = []

    for word in words:
        index = word_index.get(word, 2)
        if index < MAX_FEATURES:
            encoded.append(index + 3)
        else:
            encoded.append(2)

    padded = pad_sequences(
        [encoded],
        maxlen=MAX_LEN
    )

    return padded


def predict_sentiment(text):
    processed = preprocess_text(text)

    prediction = model.predict(
        processed,
        verbose=0
    )[0][0]

    sentiment = (
        "Positive"
        if prediction >= 0.5
        else "Negative"
    )

    return sentiment, float(prediction)