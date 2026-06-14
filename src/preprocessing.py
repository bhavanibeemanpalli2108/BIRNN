from tensorflow.keras.datasets import imdb

word_index = imdb.get_word_index()

reverse_word_index = {
    value + 3: key for key, value in word_index.items()
}

reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNK>"
reverse_word_index[3] = "<UNUSED>"


def decode_review(encoded_review):
    return " ".join(
        reverse_word_index.get(i, "?") for i in encoded_review
    )