import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score)
import joblib

def prepare_features(data):
    model_data = data.copy()

    exclude_cols = ['employee_id', 'satisfaction_category', 'overall_satisfaction',
                    'department', 'role', 'tenure', 'age_group', 'gender']

    comment_cols = [c for c in model_data.columns if '_comment' in c]
    processed_cols = [c for c in model_data.columns if '_processed' in c]
    exclude_cols += comment_cols + processed_cols

    label_cols = [c for c in model_data.columns if '_sentiment_label' in c and '_encoded' not in c]
    exclude_cols += label_cols

    feature_cols = [c for c in model_data.columns if c not in exclude_cols]
    feature_cols = [c for c in feature_cols if model_data[c].dtype in ['int64', 'float64']]

    X = model_data[feature_cols].copy()
    X = X.fillna(X.median())

    le = LabelEncoder()
    y = le.fit_transform(data['satisfaction_category'])

    print(f"Features selected: {len(feature_cols)}")
    print(f"Target classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")

    return X, y, feature_cols, le


def train_logistic_regression(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(multi_class='multinomial', max_iter=1000,
                               class_weight='balanced', random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    metrics = evaluate_model(y_test, y_pred, model, X_test_scaled, "Logistic Regression")
    metrics['scaler'] = scaler
    metrics['model'] = model
    return metrics


def train_random_forest(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier(n_estimators=200, max_depth=10,
                                   class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_model(y_test, y_pred, model, X_test, "Random Forest")
    metrics['model'] = model
    return metrics


def evaluate_model(y_test, y_pred, model, X_test, model_name):
    print(f"\n{'='*50}")
    print(f"{model_name}")
    print(f"{'='*50}")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"\nConfusion Matrix:")
    print(cm)

    cv_scores = None
    try:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_test, y_test, cv=cv, scoring='f1_weighted')
        print(f"\nCross-val F1 scores: {cv_scores}")
        print(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    except Exception as e:
        print(f"CV failed: {e}")

    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'cv_scores': cv_scores,
    }


def get_feature_importance(model, feature_names, model_type):
    if model_type == 'Logistic Regression':
        importance = np.abs(model.coef_).mean(axis=0)
    else:
        importance = model.feature_importances_

    fi_df = pd.DataFrame({'feature': feature_names, 'importance': importance})
    fi_df = fi_df.sort_values('importance', ascending=False)
    return fi_df


def run_pipeline(data, test_size=0.25):
    print("=" * 60)
    print("MODELING PIPELINE")
    print("=" * 60)

    X, y, feature_cols, label_encoder = prepare_features(data)
    print(f"\nFeature matrix shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    lr_results = train_logistic_regression(X_train, y_train, X_test, y_test)
    rf_results = train_random_forest(X_train, y_train, X_test, y_test)

    best_model = 'Random Forest' if rf_results['f1_score'] >= lr_results['f1_score'] else 'Logistic Regression'
    print(f"\nBest model: {best_model}")

    if best_model == 'Random Forest':
        final_model = rf_results['model']
        importance = get_feature_importance(final_model, feature_cols, 'Random Forest')
    else:
        final_model = lr_results['model']
        final_model.named_steps = {}
        importance = get_feature_importance(final_model, feature_cols, 'Logistic Regression')

    print(f"\nTop 10 Most Important Features:")
    print(importance.head(10).to_string(index=False))

    joblib.dump(final_model, 'models/satisfaction_model.pkl')
    joblib.dump(label_encoder, 'models/label_encoder.pkl')
    print(f"\nModel saved to models/satisfaction_model.pkl")

    if best_model == 'Logistic Regression':
        scaler = lr_results.get('scaler')
        if scaler:
            joblib.dump(scaler, 'models/scaler.pkl')
            print(f"Scaler saved to models/scaler.pkl")

    return {
        'lr_results': lr_results,
        'rf_results': rf_results,
        'best_model': best_model,
        'feature_importance': importance,
        'feature_cols': feature_cols,
        'label_encoder': label_encoder,
    }


if __name__ == '__main__':
    try:
        data = pd.read_csv('data/processed/data_with_text_features.csv')
    except FileNotFoundError:
        data = pd.read_csv('data/processed/cleaned_merged_data.csv')
    results = run_pipeline(data)
