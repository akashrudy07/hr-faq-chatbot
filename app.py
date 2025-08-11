import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
df = pd.read_csv("faqs.csv")  # Ensure columns: 'Question', 'Answer'

# Create TF-IDF model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Question'])

def get_answer(user_query):
    query_vec = vectorizer.transform([user_query])
    similarity = cosine_similarity(query_vec, X)
    idx = similarity.argmax()
    return df.iloc[idx]['Answer']

# Streamlit UI
st.title("🤖 AI-Powered HR FAQ Chatbot")
st.write("Ask me anything about HR policies!")

user_input = st.text_input("Enter your HR question:")

if st.button("Get Answer"):
    if user_input.strip():
        answer = get_answer(user_input)
        st.success(answer)
    else:
        st.warning("Please enter a question.")
