from flask import Flask, request, jsonify, render_template
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import sqlite3
from datetime import datetime
import os

app = Flask(__name__)

# Ensure NLTK datasets are downloaded (if not already)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Database Setup
DB_FILE = 'history.db'

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load model and vectorizer
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
except FileNotFoundError:
    print("Error: model.pkl or vectorizer.pkl not found. Please run train.py first.")
    model = None
    vectorizer = None

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(tokens)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Model is not loaded properly. Check backend logs.'}), 500

    data = request.json
    if not data or 'message' not in data:
        return jsonify({'error': 'No message provided.'}), 400

    message = data['message']
    
    # Preprocess
    processed_message = preprocess_text(message)
    
    # Vectorize
    vec_message = vectorizer.transform([processed_message])
    
    # Predict & Get Probabilities
    prediction = model.predict(vec_message)[0] # 'spam' or 'ham'
    probabilities = model.predict_proba(vec_message)[0] # [prob_ham, prob_spam]
    
    # MultinomialNB classes_ attribute order is usually lexicographical: ['ham', 'spam']
    # Let's map probabilities correctly. 
    # Usually: index 0 = 'ham', index 1 = 'spam' (but we can check model.classes_)
    # Assuming standard order:
    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[class_index] * 100
    
    result = 'Spam' if prediction == 'spam' else 'Not Spam'
    
    # Save to database
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('INSERT INTO messages (message, prediction, confidence) VALUES (?, ?, ?)',
              (message, result, round(confidence, 2)))
    new_id = c.lastrowid
    conn.commit()
    conn.close()
    
    return jsonify({
        'id': new_id,
        'result': result,
        'confidence': round(confidence, 2),
        'message': message
    })

@app.route('/history', methods=['GET'])
def get_history():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    # Get last 20 messages, ordered by newest first
    c.execute('SELECT * FROM messages ORDER BY timestamp DESC LIMIT 20')
    rows = c.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            'id': row['id'],
            'message': row['message'],
            'result': row['prediction'],
            'confidence': row['confidence'],
            'timestamp': row['timestamp']
        })
        
    return jsonify(history)

@app.route('/history', methods=['DELETE'])
def clear_history():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('DELETE FROM messages')
    conn.commit()
    conn.close()
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    app.run(debug=True)
