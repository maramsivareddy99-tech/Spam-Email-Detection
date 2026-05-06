import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle
import os

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords and non-alphabetic tokens
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(tokens)

def main():
    print("Downloading dataset...")
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    
    # Read the dataset (tab separated)
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    
    print(f"Dataset loaded with {len(df)} records.")
    
    print("Preprocessing text...")
    df['processed_message'] = df['message'].apply(preprocess_text)
    
    # Features and labels
    X = df['processed_message']
    y = df['label'] # 'spam' or 'ham'
    
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)
    
    print("Splitting dataset into 80/20 train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
    
    print("Training Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n--- Model Results ---")
    print(f"Accuracy Score: {acc * 100:.2f}%")
    print("Confusion Matrix:")
    print(pd.DataFrame(cm, index=['Actual Ham', 'Actual Spam'], columns=['Predicted Ham', 'Predicted Spam']))
    print("---------------------\n")
    
    print("Saving model and vectorizer...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("Done! model.pkl and vectorizer.pkl have been created.")

if __name__ == "__main__":
    main()
