from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

model = pickle.load(open('fake_news_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news = request.form['news']
    cleaned_news = clean_text(news)
    vector = vectorizer.transform([cleaned_news])
    prediction = model.predict(vector)

    result = "Real News" if prediction[0] == 1 else "Fake News"
    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
