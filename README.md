# Spam Shield AI 🛡️✉️

A full-stack machine learning web application that intelligently classifies text messages and emails as **Spam** or **Not Spam (Ham)**. Built with a robust Python/Flask backend and a stunning, responsive, glassmorphic frontend.

## 🌟 Features

*   **High Accuracy ML Model**: Trained using the SMS Spam Collection dataset with a Multinomial Naive Bayes classifier, achieving over 97% accuracy.
*   **Natural Language Processing**: Utilizes `NLTK` for advanced text preprocessing (tokenization, stopword removal) and `scikit-learn` for TF-IDF vectorization.
*   **Real-time Confidence Gauges**: Doesn't just give a binary answer—it provides the exact percentage of the AI's confidence in its prediction via a dynamic UI progress bar.
*   **Persistent Database Logging**: Automatically logs all analyzed messages, predictions, and confidence scores into a local SQLite database (`history.db`) so your data is never lost on refresh.
*   **Modern "Glassmorphism" UI**: A premium user interface featuring dynamic floating gradient backgrounds, smooth micro-animations, and a responsive layout.
*   **Quick-Access Integrations**: Includes a built-in shortcut to open Gmail directly from the dashboard to easily copy and paste suspicious emails.

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed on your machine.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/maramsivareddy99-tech/Spam-Email-Detector.git
   cd Spam-Email-Detector
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional)** Retrain the model:
   The repository already includes the pre-trained `model.pkl` and `vectorizer.pkl`. If you wish to retrain it yourself, run:
   ```bash
   python train.py
   ```

### Running the Application

You can start the application easily by running the provided batch script:
```bash
run_app.bat
```
*(This will automatically start the Flask server and open `http://127.0.0.1:5000/` in your default web browser).*

Alternatively, you can run the server manually:
```bash
python app.py
```

## 🛠️ Technology Stack
*   **Backend**: Python, Flask, SQLite3
*   **Machine Learning**: scikit-learn (TF-IDF, MultinomialNB), NLTK, Pandas
*   **Frontend**: HTML5, Vanilla CSS3 (Custom Glassmorphism Design), JavaScript (Fetch API)

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page if you want to contribute.

## 📝 License
This project is open source and available under the [MIT License](LICENSE).
