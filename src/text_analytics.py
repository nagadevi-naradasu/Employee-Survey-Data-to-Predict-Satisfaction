import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings
warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    try:
        nltk.download('punkt_tab', quiet=True)
    except:
        pass

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)


def get_sentiment(text):
    if not isinstance(text, str) or len(text.strip()) == 0:
        return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 0.0, 'label': 'neutral'}
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    if scores['compound'] >= 0.05:
        scores['label'] = 'positive'
    elif scores['compound'] <= -0.05:
        scores['label'] = 'negative'
    else:
        scores['label'] = 'neutral'
    return scores


def extract_tfidf_features(texts, max_features=100, ngram_range=(1, 2)):
    processed = [preprocess_text(t) for t in texts]
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,)
    tfidf_matrix = vectorizer.fit_transform(processed)
    feature_names = vectorizer.get_feature_names_out()
    return tfidf_matrix, feature_names, vectorizer


def process_all_comments(data):
    comment_cols = [c for c in data.columns if '_comment' in c]
    print(f"Processing {len(comment_cols)} comment columns")

    all_sentiments = {}
    all_processed_texts = {}

    for col in comment_cols:
        dimension = col.replace('_comment', '')
        print(f"  Processing: {col}")

        data[col] = data[col].fillna('No response provided').astype(str)
        sentiments = data[col].apply(lambda x: get_sentiment(x))
        sentiment_df = pd.DataFrame(sentiments.tolist(), index=data.index)
        sentiment_df.columns = [f'{dimension}_sentiment_{c}' for c in sentiment_df.columns]
        all_sentiments[dimension] = sentiment_df

        processed = data[col].apply(preprocess_text)
        all_processed_texts[dimension] = processed
        data[f'{dimension}_processed'] = processed

    sentiment_combined = pd.concat(all_sentiments.values(), axis=1)
    data = pd.concat([data, sentiment_combined], axis=1)

    compound_cols = [c for c in data.columns if '_sentiment_compound' in c]
    if compound_cols:
        data['avg_comment_sentiment'] = data[compound_cols].mean(axis=1)

    label_cols = [c for c in data.columns if '_sentiment_label' in c]
    for col in label_cols:
        data[f'{col}_encoded'] = data[col].map({'positive': 2, 'neutral': 1, 'negative': 0})

    sent_encoded = [c for c in data.columns if '_sentiment_label_encoded' in c]
    if sent_encoded:
        data['avg_sentiment_score'] = data[sent_encoded].mean(axis=1)

    return data, all_processed_texts


def create_tfidf_features(data, max_features=100):
    comment_cols = [c for c in data.columns if '_comment' in c]
    for col in comment_cols:
        data[col] = data[col].fillna('No response provided').astype(str)
    all_texts = data[comment_cols].agg(' '.join, axis=1)
    tfidf_matrix, feature_names, vectorizer = extract_tfidf_features(
        all_texts, max_features=max_features
    )
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'tfidf_{fn}' for fn in feature_names],
        index=data.index
    )
    return tfidf_df, vectorizer, feature_names


def run_pipeline(data):
    print("=" * 60)
    print("TEXT ANALYTICS PIPELINE")
    print("=" * 60)

    data_with_sentiment, processed_texts = process_all_comments(data)
    print(f"\nSentiment columns added: {[c for c in data_with_sentiment.columns if '_sentiment' in c]}")

    tfidf_df, vectorizer, feature_names = create_tfidf_features(data_with_sentiment, max_features=50)
    print(f"TF-IDF features created: {len(feature_names)}")

    final_data = pd.concat([data_with_sentiment, tfidf_df], axis=1)
    print(f"\nFinal data shape with all features: {final_data.shape}")

    return final_data, vectorizer, processed_texts


if __name__ == '__main__':
    data = pd.read_csv('data/processed/cleaned_merged_data.csv')
    result, vec, texts = run_pipeline(data)
    result.to_csv('data/processed/data_with_text_features.csv', index=False)
    print(f"\nSaved to data/processed/data_with_text_features.csv")
