# Smart Support FAQ Chatbot

A polished AI-powered customer support chatbot for "LearnMate" (a fictional online learning platform), built to match user queries with an FAQ database automatically.

## Features
- **Smart NLP Matching**: Uses TF-IDF vectorization and Cosine Similarity to find the best response to the user's question, even if not typed exactly as the original FAQ.
- **Intelligent Fallback**: Understands when it's not confident and requests the user to rephrase.
- **Contextual Suggestions**: Recommends related questions from the matched topic/category after each interaction.
- **Modern Support Dashboard UI**: Features a sleek, responsive design with category filtering, quick-question chips, clear status indicators, and clean typography.
- **No External APIs needed**: Everything runs fully locally with scikit-learn.

## Tech Stack
- **Backend**: Python, Flask
- **Machine Learning**: scikit-learn (TF-IDF Vectorizer, Cosine Similarity)
- **Frontend**: HTML5, Vanilla CSS3 (Custom Variables, Flexbox/Grid), Vanilla JavaScript

## Run Locally

1. Create a virtual environment (optional but recommended).
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Run the app:
```bash
python app.py
```
4. Access the app in your browser at `http://127.0.0.1:5020`

## How It Works
The chatbot loads the dataset from `faqs.json`. During initialization, it combines each question and its category into a single text block, which is then vectorized using `TfidfVectorizer` (Term Frequency-Inverse Document Frequency). When a user submits a question, it is vectorized the exact same way, and the chatbot calculates the `cosine_similarity` between the user's vector and the document vectors to find the highest-scoring match. A threshold of `0.2` is used to ensure a minimum level of confidence.
