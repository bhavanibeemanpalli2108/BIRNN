import pickle


def save_history(history, filepath):
    with open(filepath, "wb") as file:
        pickle.dump(history.history, file)


def load_history(filepath):
    with open(filepath, "rb") as file:
        return pickle.load(file)