# Spam Detection System

A polished local web application for detecting whether a message is **spam** or **not spam** using an explainable machine learning pipeline. The project is designed for a university AI and probability presentation, so it focuses on clarity, interpretability, and easy live demonstration.

## Project Idea

The system takes a user message from a browser interface, converts the text into numerical features with **TF-IDF**, and classifies it with **Multinomial Naive Bayes**. The application then presents:

- The predicted class: Spam or Not Spam
- A confidence score from `predict_proba`
- Important words/features that influenced the decision
- Simple local visualizations
- A short explanation that is easy to present in class

## Folder Structure

```text
spam_detection_project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── presentation_outline.md
├── dataset/
│   └── messages.csv
├── model/
│   ├── model_metadata.joblib
│   ├── naive_bayes_model.joblib
│   └── tfidf_vectorizer.joblib
├── templates/
│   └── index.html
└── static/
    ├── app.js
    └── style.css
```

## Installation

1. Open a terminal in the project folder:

   ```bash
   cd spam_detection_project
   ```

2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

## How To Train

Run the training script to build the saved model files inside the `model/` folder:

```bash
python train_model.py
```

## How To Run The Web App

Start the Flask server:

```bash
python app.py
```

Then open the local Flask URL shown in the terminal, usually:

```text
http://127.0.0.1:5000/
```

## Exact Commands

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

## How The Model Works

- **TF-IDF Vectorization** converts each message into numerical values based on word importance.
- **Multinomial Naive Bayes** estimates the probability of the message belonging to the spam or ham class.
- **`predict_proba`** provides a confidence score that can be shown in the interface.
- Important input terms are highlighted using the learned word probabilities from the Naive Bayes model.

## Demo Messages

Try these messages during your presentation:

1. `Congratulations! You have won a free prize. Click now to claim your reward.`
2. `Urgent action needed to restore your online banking. Verify your details now.`
3. `Hi, are we still meeting in the library after the 10 am class?`
4. `Please send me the updated project report by tonight.`
5. `Claim your cash bonus today with this exclusive limited offer.`

## Example Screenshots

Add your screenshots here before submission:

- `homepage.png`
- `prediction-spam.png`
- `prediction-ham.png`

## Notes For Submission

- The app runs fully **locally** and does not require deployment.
- If model files are missing, the Flask app attempts to train them automatically.
- The dataset is intentionally small and explainable, which makes it suitable for classroom discussion and live demos.
