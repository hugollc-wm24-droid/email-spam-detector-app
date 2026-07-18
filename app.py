import streamlit as st
import joblib

# 1. Load the saved model and vectorizer
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# 2. Design the Website UI
st.title("🚨 Email Spam Detector")
st.write("Enter an email or text message below to check if it's spam!")

# Create a text box for user input
user_input = st.text_area("Email Content:", height=150)

# Create a button to trigger the prediction
if st.button("Check for Spam"):
    if user_input:
        # Convert the text to math using the vectorizer
        vectorized_text = vectorizer.transform([user_input])
        
        # Make the prediction
        prediction = model.predict(vectorized_text)[0]
        
        # Display the result
        if prediction == 1:
            st.error("🚨 Warning: This looks like SPAM!")
        else:
            st.success("✅ This looks like a NORMAL email.")
    else:
        st.warning("Please enter some text first.")