import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("spam.csv", encoding="latin-1")[['v1','v2']]
    data.columns = ['label','message']
    return data

data = load_data()

# Preprocess
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['message'])
y = data['label'].map({'ham':0, 'spam':1})

# Train models
models = {
    "Naïve Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True),
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier()
}
for name, model in models.items():
    model.fit(X, y)

# Streamlit UI
st.title("Email Spam Classification System")
st.write("Enter an email message below to check if it's **Spam** or **Ham**")

email_text = st.text_area("Email Content", height=150)

if st.button("Classify"):
    if email_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        features = vectorizer.transform([email_text])
        predictions = {name: model.predict(features)[0] for name, model in models.items()}
        votes = sum(predictions.values())
        final = 1 if votes > len(models)/2 else 0
        result = "SPAM 🚨" if final == 1 else "HAM ✅"
        
        st.subheader("📊 Results")
        st.write(f"**Final Prediction:** {result}")
        
        st.write("### Individual Model Predictions")
        for name, pred in predictions.items():
            st.write(f"- {name}: {'Spam' if pred==1 else 'Ham'}")
