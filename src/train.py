import os

from src.data_loader import load_dataset
from src.model_builder import build_model
from src.utils import save_history


ARTIFACT_DIR = "artifacts"


def train_pipeline():

    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_dataset()

    model = build_model()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=5,
        batch_size=64,
    )

    model.save(
        os.path.join(
            ARTIFACT_DIR,
            "bilstm_model.keras"
        )
    )

    save_history(
        history,
        os.path.join(
            ARTIFACT_DIR,
            "history.pkl"
        )
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test
    )

    print(f"\nTest Accuracy: {accuracy:.4f}")