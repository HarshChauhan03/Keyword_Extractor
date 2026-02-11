from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Sample paragraph
text = """
Artificial Intelligence and Machine Learning are transforming industries.
AI systems use data to make intelligent decisions.
Natural Language Processing helps machines understand human language.
Machine Learning models improve automatically through experience.
"""

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words='english')

# Fit and transform
X = vectorizer.fit_transform([text])

# Get feature names and scores
feature_names = vectorizer.get_feature_names_out()
tfidf_scores = X.toarray()[0]

# Get top 5 keywords
top_indices = np.argsort(tfidf_scores)[-5:][::-1]

print("🔑 Top Extracted Keywords:\n")
for idx in top_indices:
    print(f"{feature_names[idx]}  →  Score: {round(tfidf_scores[idx], 3)}")
