# Employee Engagement Survey Analysis

Predict employee satisfaction from survey responses using statistical analysis, NLP, and machine learning.

## Executive Summary

This project analyzes synthetic employee engagement survey data from 500 employees across 8 departments. It identifies Work-Life Balance and Diversity & Inclusion as the strongest drivers of satisfaction, with Customer Support and Operations as the lowest-scoring departments. A Random Forest classifier predicts satisfaction category with 88% accuracy (F1: 0.88).

### Key Recommendations
1. **Customer Support & Ops Improvement** — Focus on Work-Life Balance in lowest-scoring departments
2. **Strengthen Work-Life Balance** — Company-wide "right to disconnect" policy
3. **Career Growth for Junior Staff** — Mentorship programs and career frameworks

## Project Structure

```
├── data/
│   ├── raw/                      # Raw survey + demographics CSV
│   └── processed/                # Cleaned and feature-engineered data
├── notebooks/
│   ├── 01_data_preparation.ipynb # Cleaning, merging, feature engineering
│   ├── 02_eda_statistical_analysis.ipynb  # EDA, hypothesis tests, correlations
│   ├── 03_text_analytics_feature_engineering.ipynb  # NLP, sentiment, TF-IDF
│   └── 04_modeling.ipynb         # Classification models, evaluation
├── src/
│   ├── data_generation.py        # Synthetic data generator
│   ├── data_preprocessing.py     # Cleaning and merging pipeline
│   ├── statistical_analysis.py   # Hypothesis testing and correlation
│   ├── text_analytics.py         # Sentiment analysis and TF-IDF
│   ├── modeling.py               # Model training and evaluation
│   └── generate_notebooks.py     # Notebook builder
├── dashboard/
│   └── app.py                    # Streamlit interactive dashboard
├── models/
│   ├── satisfaction_model.pkl    # Trained Random Forest
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── reports/
│   └── final_report.md           # Findings and recommendations
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd employee-survey-analysis

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data (skip if using real data)
python src/data_generation.py
```

### Run the Full Pipeline

```bash
# 1. Data preprocessing: clean, merge, engineer features
python src/data_preprocessing.py

# 2. Statistical analysis: hypothesis tests, correlations
python src/statistical_analysis.py

# 3. Text analytics: sentiment, TF-IDF features
python src/text_analytics.py

# 4. Predictive modeling: train and evaluate classifiers
python src/modeling.py
```

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

### Run Jupyter Notebooks

```bash
jupyter notebook notebooks/
```

## Methodology

### Statistical Analysis
- **Kruskal-Wallis / ANOVA** with post-hoc tests for group comparisons
- **Effect sizes** (eta-squared, Cramer's V) reported alongside p-values
- **Bonferroni correction** applied for multiple comparisons
- **Pearson correlation** with significance testing for dimension relationships

### Text Analytics
- **Preprocessing**: Tokenization, stop-word removal, lemmatization
- **Sentiment**: VADER sentiment analysis (compound scores + labels)
- **Features**: TF-IDF unigrams + bigrams (100 features)

### Machine Learning
- **Models**: Logistic Regression (baseline) vs Random Forest
- **Validation**: 5-fold stratified cross-validation
- **Metrics**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Interpretation**: Feature importance analysis

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|:--------:|:---------:|:------:|:--------:|
| Logistic Regression | 84.0% | 0.848 | 0.840 | 0.842 |
| **Random Forest** | **88.0%** | **0.879** | **0.880** | **0.879** |

### Top Predictive Features
1. Positive Work Environment (composite)
2. Average Dimension Score (composite)
3. Support Systems (composite)
4. Personal Fulfillment (composite)
5. Diversity & Inclusion
6. Work-Life Balance

## Technologies

- **Python**: pandas, numpy, scikit-learn, scipy, statsmodels
- **NLP**: NLTK, VADER, TF-IDF
- **Visualization**: Plotly, Streamlit, matplotlib, seaborn
- **Modeling**: Logistic Regression, Random Forest
