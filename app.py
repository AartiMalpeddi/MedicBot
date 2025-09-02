from flask import Flask, render_template, request
import pickle 
import re
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

with open('model/medicbot_model.pkl', 'rb') as f:
    X, answers, vectorizer, questions = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/chat', methods=['GET', 'POST'])
def chatbot():
    response = ""
    user_input = ""
    if request.method == 'POST':
        user_input = request.form['query']
        clean_input = clean_text(user_input)
        input_vec = vectorizer.transform([clean_input])
        sim = cosine_similarity(input_vec, X)
        idx = sim.argmax()
        response = answers[idx] if sim[0][idx] > 0.3 else "Sorry, I don't understand. Please consult a doctor."
    return render_template('chat.html', response=response, user_input=user_input)

if __name__ == '__main__':
    app.run(debug=True)
