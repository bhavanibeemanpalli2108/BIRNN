from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_FEATURES = 10000
MAX_LEN = 200

def load_dataset():
    (X_train, y_train), (X_test, y_test) = imdb.load_data(
        num_words=MAX_FEATURES
    )

    X_train = pad_sequences(X_train, maxlen=MAX_LEN)
    X_test = pad_sequences(X_test, maxlen=MAX_LEN)

    return X_train, X_test, y_train, y_test