from flask import Flask, render_template, request
import joblib
import re
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ==========================================
# Flask App
# ==========================================

app = Flask(__name__)

# ==========================================
# Load Model & TF-IDF Vectorizer
# ==========================================

model = joblib.load("model/logistic_regression_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

# ==========================================
# NLP Resources
# ==========================================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ==========================================
# Text Preprocessing Function
# ==========================================

def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove Emojis
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )

    text = emoji_pattern.sub("", text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = " ".join(text.split())

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Convert list back to sentence
    return " ".join(tokens)

# ==========================================
# Home Page
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")

# ==========================================
# Prediction Route
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    tweet = request.form["tweet"]

    cleaned_tweet = preprocess_text(tweet)

    vector = tfidf.transform([cleaned_tweet])

    prediction = model.predict(vector)[0]

    confidence = model.predict_proba(vector)[0]

    if prediction == 1:
        result = "🚨 Disaster Tweet"
        score = round(confidence[1] * 100, 2)
        color = "danger"

    else:
        result = "✅ Non-Disaster Tweet"
        score = round(confidence[0] * 100, 2)
        color = "success"

    return render_template(
        "index.html",
        prediction=result,
        confidence=score,
        tweet=tweet,
        color=color
    )

# ==========================================
# Run Application
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)