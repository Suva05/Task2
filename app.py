import streamlit as st
import re
import pickle

# --------------------------
# Resume Cleaning Function
# --------------------------
def clean_resume(txt):
    txt = re.sub(r'<.*?>', ' ', txt)  # remove HTML tags
    txt = re.sub(r'http\S+|www\S+|https\S+', ' ', txt, flags=re.MULTILINE)  # remove URLs
    txt = re.sub(r'@\w+|#\w+', ' ', txt)  # remove mentions and hashtags
    txt = re.sub(r'\d+', ' ', txt)  # remove numbers
    txt = txt.lower()  # lowercase text
    txt = re.sub(r'\s+', ' ', txt).strip()  # remove extra spaces
    return txt

# --------------------------
# Load Trained Model + Vectorizer
# --------------------------
# ⚠ Replace 'model.pkl' and 'vectorizer.pkl' with your actual saved files
with open("rf_classifier_categorization.pkl", "rb") as f:
    rf = pickle.load(f)

with open("tf_classifier_categorization.pkl", "rb") as f:
    Tf = pickle.load(f)

# --------------------------
# Prediction Function
# --------------------------
def predict_category(resume_text):
    cleaned_text = clean_resume(resume_text)
    transformed_text = Tf.transform([cleaned_text])   # transform only
    resume_category = rf.predict(transformed_text)
    return resume_category[0]

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="Resume Category Predictor", layout="centered")

st.title("📄 Resume Category Prediction App")
st.write("Paste your resume text below to predict its category.")

resume_input = st.text_area("Enter Resume Text", height=300)

if st.button("Predict Category"):
    if resume_input.strip() == "":
        st.warning("⚠ Please enter some resume text before predicting.")
    else:
        category = predict_category(resume_input)
        st.success(f"✅ Predicted Resume Category: *{category}*")