import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_raw_data():
    survey = pd.read_csv('data/raw/survey_responses.csv')
    demographics = pd.read_csv('data/raw/employee_demographics.csv')
    return survey, demographics

def inspect_data(df, name="dataset"):
    print(f"\n{'='*60}")
    print(f"{name} Inspection")
    print(f"{'='*60}")
    print(f"Shape: {df.shape}")
    print(f"\nData types:\n{df.dtypes.value_counts()}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    return df.isnull().sum()

def clean_survey_responses(survey):
    df = survey.copy()

    initial_missing = df.isnull().sum().sum()
    print(f"\nInitial missing values: {initial_missing}")

    dim_cols = ['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness',
                'CareerGrowth', 'Compensation', 'DiversityInclusion']
    comment_cols = [c for c in df.columns if '_comment' in c]

    for col in dim_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Imputed {col} with median: {median_val}")

    for col in comment_cols:
        if col in df.columns:
            df[col] = df[col].fillna('No response provided')
            print(f"  Filled missing {col} with 'No response provided'")

    if 'overall_satisfaction' in df.columns and df['overall_satisfaction'].isnull().any():
        df['overall_satisfaction'] = df['overall_satisfaction'].fillna(
            df[dim_cols].mean(axis=1)
        )

    df['satisfaction_category'] = df['satisfaction_category'].fillna(
        pd.cut(df['overall_satisfaction'], bins=[0, 2.5, 3.8, 5.0],
               labels=['Low', 'Medium', 'High'])
    )

    final_missing = df.isnull().sum().sum()
    print(f"\nMissing after cleaning: {final_missing}")
    print(f"Total imputed values: {initial_missing - final_missing}")

    return df

def clean_demographics(demographics):
    df = demographics.copy()

    for col in ['department', 'role', 'tenure', 'age_group', 'gender']:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {col} with mode: {mode_val}")

    return df

def merge_data(survey, demographics):
    print(f"\nSurvey rows: {len(survey)}, Demographics rows: {len(demographics)}")

    merged = survey.merge(demographics, on='employee_id', how='left')

    unmatched = merged[merged['department'].isna()]
    if len(unmatched) > 0:
        print(f"WARNING: {len(unmatched)} survey responses had no matching demographics")

    print(f"Merged dataset shape: {merged.shape}")
    return merged

def feature_engineer(df):
    data = df.copy()

    dim_cols = ['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness',
                'CareerGrowth', 'Compensation', 'DiversityInclusion']

    data['avg_dimension_score'] = data[dim_cols].mean(axis=1)

    data['score_variance'] = data[dim_cols].var(axis=1)

    data['engagement_gap'] = data['Engagement'] - data['avg_dimension_score']
    data['wlb_gap'] = data['WorkLifeBalance'] - data['avg_dimension_score']

    le_dict = {}
    for col in ['department', 'role', 'tenure', 'age_group', 'gender']:
        if col in data.columns:
            le = LabelEncoder()
            data[f'{col}_encoded'] = le.fit_transform(data[col].astype(str))
            le_dict[col] = dict(zip(le.classes_, le.transform(le.classes_)))

    return data, le_dict

def create_composite_scores(df):
    composites = pd.DataFrame(index=df.index)

    composites['positive_work_environment'] = df[
        ['Engagement', 'ManagerEffectiveness', 'DiversityInclusion']
    ].mean(axis=1)

    composites['support_systems'] = df[
        ['ManagerEffectiveness', 'CareerGrowth', 'Compensation']
    ].mean(axis=1)

    composites['personal_fulfillment'] = df[
        ['Engagement', 'CareerGrowth', 'WorkLifeBalance']
    ].mean(axis=1)

    return composites

def run_pipeline():
    print("=" * 60)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    survey, demographics = load_raw_data()

    print("\n--- Raw Survey Data ---")
    inspect_data(survey, "Raw Survey")

    print("\n--- Raw Demographics ---")
    inspect_data(demographics, "Raw Demographics")

    survey_clean = clean_survey_responses(survey)
    demographics_clean = clean_demographics(demographics)

    merged = merge_data(survey_clean, demographics_clean)

    merged_engineered, label_encoders = feature_engineer(merged)

    composites = create_composite_scores(merged)

    for col in composites.columns:
        merged_engineered[col] = composites[col]

    merged_engineered.to_csv('data/processed/cleaned_merged_data.csv', index=False)
    composites.to_csv('data/processed/composite_scores.csv', index=False)

    print(f"\n{'='*60}")
    print("PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Final dataset shape: {merged_engineered.shape}")
    print(f"Columns: {list(merged_engineered.columns)}")
    print(f"Missing values: {merged_engineered.isnull().sum().sum()}")

    return merged_engineered, composites, label_encoders

if __name__ == '__main__':
    run_pipeline()
