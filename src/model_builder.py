from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
)

MAX_FEATURES = 10000
EMBEDDING_DIM = 128
MAX_LEN = 200


def build_model():
    model = Sequential([
        Embedding(
            input_dim=MAX_FEATURES,
            output_dim=EMBEDDING_DIM,
            input_length=MAX_LEN
        ),

        Bidirectional(
            LSTM(
                64,
                return_sequences=True
            )
        ),

        Dropout(0.3),

        Bidirectional(
            LSTM(
                32
            )
        ),

        Dense(32, activation="relu"),
        Dropout(0.2),

        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model