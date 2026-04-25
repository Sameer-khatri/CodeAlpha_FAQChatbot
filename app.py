import json
import os
import random
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
FAQ_PATH = BASE_DIR / "faqs.json"

def load_faqs():
    with FAQ_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)

FAQS = load_faqs()

# Extract unique categories
CATEGORIES = sorted(list(set(item["category"] for item in FAQS)))

# For better matching, combine category and question
DOCUMENTS = [f"{item['category']} {item['question']}" for item in FAQS]
VECTORIZER = TfidfVectorizer(stop_words="english")
DOCUMENT_VECTORS = VECTORIZER.fit_transform(DOCUMENTS)

def get_best_answer(user_question: str):
    user_vector = VECTORIZER.transform([user_question])
    scores = cosine_similarity(user_vector, DOCUMENT_VECTORS)[0]
    best_index = scores.argmax()
    best_score = float(scores[best_index])
    
    if best_score < 0.2:
        return {
            "answer": "I could not find an exact answer. Try rephrasing or choose one of the topics from the sidebar.",
            "matched_question": None,
            "category": None,
            "score": round(best_score, 3),
            "suggested_questions": []
        }
        
    best_match = FAQS[best_index]
    category = best_match["category"]
    
    # Get suggested questions from the same category
    same_cat_faqs = [faq for faq in FAQS if faq["category"] == category and faq["question"] != best_match["question"]]
    suggested = random.sample(same_cat_faqs, min(3, len(same_cat_faqs)))
    suggested_questions = [sq["question"] for sq in suggested]
    
    return {
        "answer": best_match["answer"],
        "matched_question": best_match["question"],
        "category": category,
        "score": round(best_score, 3),
        "suggested_questions": suggested_questions
    }

@app.route("/")
def index():
    return render_template("index.html", faqs=FAQS, categories=CATEGORIES)

@app.route("/faqs")
def get_faqs():
    return jsonify(FAQS)

@app.post("/ask")
def ask():
    payload = request.get_json(force=True)
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    return jsonify(get_best_answer(question))

if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5020)))
