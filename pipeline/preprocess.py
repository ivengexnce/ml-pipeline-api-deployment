import re
import string

# Built-in robust stopwords fallback if NLTK corpus is not installed
COMMON_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me",
    "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll",
    "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where", "where's",
    "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves"
}

def clean_text(text: str) -> str:
    """
    End-to-End text cleaner:
    1. Lowercasing
    2. Punctuation & special character removal
    3. Stopword removal
    4. Simple suffix stemming
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs, emails, and phone numbers patterns
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d{10,}', ' phonenumber ', text)

    # 3. Remove punctuation
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)

    # 4. Tokenize & remove stopwords
    tokens = text.split()
    tokens = [w for w in tokens if w not in COMMON_STOPWORDS and len(w) > 1]

    # 5. Basic stemmer rule
    stemmed = []
    for w in tokens:
        if w.endswith('ing') and len(w) > 5:
            w = w[:-3]
        elif w.endswith('ed') and len(w) > 4:
            w = w[:-2]
        elif w.endswith('ly') and len(w) > 4:
            w = w[:-2]
        elif w.endswith('es') and len(w) > 4:
            w = w[:-2]
        elif w.endswith('s') and len(w) > 3:
            w = w[:-1]
        stemmed.append(w)

    return " ".join(stemmed)
