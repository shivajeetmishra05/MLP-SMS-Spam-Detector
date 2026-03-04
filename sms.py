import streamlit as st
import joblib
model = joblib.load('mlp_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.title("SMS Spam Detection Classifier")

user_input = st.text_area("Enter SMS text: ")
input = user_input.strip()

if st.button("Predict"):
    if input != "":
        transformed = vectorizer.transform([input])
        prediction = model.predict(transformed)[0]
        if prediction == 1:
            st.error("Spam message")
        else:
            st.success("Not Spam")
    else:
        st.warning("Please enter a message")