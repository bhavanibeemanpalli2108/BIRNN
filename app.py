import streamlit as st

from src.predict import predict_sentiment

st.set_page_config(
    page_title="BiLSTM Sentiment Analysis",
    page_icon="🎬"
)

st.title("🎬 Movie Review Sentiment Analysis")
st.write(
    "Enter a movie review below and the "
    "Bidirectional LSTM model will predict "
    "whether it is Positive or Negative."
)

review = st.text_area(
    "Enter your review:",
    height=200
)

if st.button("Predict"):

    if review.strip() == "":
        st.warning(
            "Please enter a review."
        )

    else:
        sentiment, score = predict_sentiment(
            review
        )

        st.subheader(
            f"Prediction: {sentiment}"
        )

        st.write(
            f"Confidence Score: "
            f"{score:.4f}"
        )