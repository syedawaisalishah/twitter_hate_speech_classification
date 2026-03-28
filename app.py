from flask import Flask, request, render_template
import joblib
import re
from nltk.corpus import stopwords
import nltk

# Initialize Flask app
app = Flask(__name__)

# Load the saved model, TF-IDF vectorizer, and important feature indices
loaded_model = joblib.load('hate_speech_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')
important_indices = joblib.load('important_feature_indices.pkl')

# Download NLTK stopwords
nltk.download('stopwords')

# Define a function to preprocess text
def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

# Define the prediction function
def predict_hate_speech(text):
    """
    Predict whether the input text contains hate speech or not.
    """
    # Preprocess the input text
    processed_text = preprocess_text(text)

    # Convert to vectorized format using the saved TF-IDF vectorizer
    text_vectorized = tfidf.transform([processed_text]).toarray()

    # Apply feature selection using the saved important indices
    text_selected = text_vectorized[:, important_indices]

    # Generate prediction
    prediction = loaded_model.predict(text_selected)
    prediction_proba = loaded_model.predict_proba(text_selected)

    # Map prediction to human-readable labels
    label_map = {0: "Hate Speech", 1: "Offensive", 2: "Netural"}  # Adjust based on your dataset labels

    predicted_label = label_map[prediction[0]]

    return {
        "Prediction Probability": prediction_proba[0]
    }

# Define the route for the home page
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        user_input = request.form['text']
        result = predict_hate_speech(user_input)
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
