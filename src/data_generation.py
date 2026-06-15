import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

NUM_EMPLOYEES = 500

departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations', 'Product', 'Customer Support']
roles = ['Junior', 'Senior', 'Lead', 'Manager', 'Director']
tenure_buckets = ['0-1 years', '1-3 years', '3-5 years', '5-10 years', '10+ years']
age_groups = ['20s', '30s', '40s', '50+']
genders = ['Male', 'Female', 'Non-Binary']

employee_ids = [f'EMP{i:04d}' for i in range(1, NUM_EMPLOYEES + 1)]

demographics = pd.DataFrame({
    'employee_id': employee_ids,
    'department': random.choices(departments, weights=[25, 20, 12, 8, 10, 13, 7, 5], k=NUM_EMPLOYEES),
    'role': random.choices(roles, weights=[30, 30, 20, 15, 5], k=NUM_EMPLOYEES),
    'tenure': random.choices(tenure_buckets, weights=[20, 25, 22, 18, 15], k=NUM_EMPLOYEES),
    'age_group': random.choices(age_groups, weights=[30, 35, 22, 13], k=NUM_EMPLOYEES),
    'gender': random.choices(genders, weights=[48, 48, 4], k=NUM_EMPLOYEES),
})

demographics.to_csv('data/raw/employee_demographics.csv', index=False)
print(f"Demographics saved: {len(demographics)} employees")

survey_data = []
open_ended_prompts = {
    'Engagement': [
        "I feel energized and motivated to contribute to my team's success every day.",
        "I am proud of the work I do and feel it has a meaningful impact on the company.",
        "My work gives me a sense of personal accomplishment and professional growth.",
        "I often feel bored or disengaged with my daily tasks and responsibilities.",
        "I feel valued and recognized for the contributions I make to the organization.",
    ],
    'WorkLifeBalance': [
        "My workload is manageable and I can maintain a healthy work-life balance.",
        "I feel pressured to respond to work messages outside of regular working hours.",
        "My organization genuinely supports flexible working arrangements and well-being.",
        "I often feel burned out due to the demands of my job and workload.",
        "I have sufficient time to recharge and pursue personal interests outside work.",
    ],
    'ManagerEffectiveness': [
        "My manager provides regular constructive feedback that helps me improve.",
        "My manager communicates clear expectations and supports my career development.",
        "I feel my manager trusts me and gives me autonomy to do my job effectively.",
        "My manager is approachable and creates a psychologically safe environment.",
        "I would like more one-on-one time and guidance from my manager.",
    ],
    'CareerGrowth': [
        "I see a clear path for career advancement within this organization.",
        "The company invests adequately in training and professional development programs.",
        "I have had opportunities to learn new skills and take on challenging projects.",
        "I feel my career growth has stagnated in my current role and team.",
        "Mentorship programs and internal mobility are well-supported at this company.",
    ],
    'Compensation': [
        "I feel my compensation is fair and competitive compared to industry standards.",
        "The benefits package (health, retirement, perks) meets my needs and expectations.",
        "I believe pay raises and bonuses are distributed fairly and transparently.",
        "I would consider leaving the company for a better compensation package elsewhere.",
        "I feel underpaid relative to the responsibilities and value I bring to the role.",
    ],
    'DiversityInclusion': [
        "My organization fosters a culture of inclusion where diverse perspectives are valued.",
        "I feel I can bring my authentic self to work without fear of judgment.",
        "Leadership demonstrates a genuine commitment to diversity and equity initiatives.",
        "I have witnessed or experienced bias or microaggressions in the workplace.",
        "The company's hiring and promotion practices are fair and equitable for all groups.",
    ],
}

satisfaction_base = {
    'Engineering': 3.4, 'Sales': 3.1, 'Marketing': 3.2, 'HR': 3.3,
    'Finance': 2.9, 'Operations': 2.7, 'Product': 3.5, 'Customer Support': 2.5
}

for idx, emp_id in enumerate(employee_ids):
    dept = demographics.loc[idx, 'department']
    role = demographics.loc[idx, 'role']
    tenure = demographics.loc[idx, 'tenure']

    base_satisfaction = satisfaction_base[dept]

    role_mod = {'Junior': -0.2, 'Senior': 0.0, 'Lead': 0.2, 'Manager': 0.3, 'Director': 0.5}[role]
    tenure_mod = {'0-1 years': 0.1, '1-3 years': -0.1, '3-5 years': 0.0, '5-10 years': 0.1, '10+ years': 0.2}[tenure]

    noise = np.random.normal(0, 0.6)

    # Convert to categorical satisfaction
    overall = base_satisfaction + role_mod + tenure_mod + noise
    overall = np.clip(overall, 1.0, 5.0)

    if overall < 2.5:
        sat_category = 'Low'
    elif overall < 3.8:
        sat_category = 'Medium'
    else:
        sat_category = 'High'

    responses = {'employee_id': emp_id, 'overall_satisfaction': round(overall, 1), 'satisfaction_category': sat_category}

    for dimension, statements in open_ended_prompts.items():
        dim_modifier = np.random.normal(0, 0.3)

        if dimension == 'WorkLifeBalance':
            dim_modifier -= 0.1 * (satisfaction_base[dept] - 3.5) * -1

        dim_score = overall + dim_modifier + np.random.normal(0, 0.3)
        dim_score = np.clip(dim_score, 1.0, 5.0)
        responses[dimension] = round(dim_score, 1)

        # Choose open-ended response biased by score
        if dim_score >= 3.5:
            choice_idx = random.choices([0, 1, 2], weights=[8, 6, 6], k=1)[0]
        elif dim_score >= 2.5:
            choice_idx = random.choices([1, 2, 4], weights=[3, 4, 3], k=1)[0]
        else:
            choice_idx = random.choices([3, 4], weights=[5, 5], k=1)[0]

        responses[f'{dimension}_comment'] = statements[choice_idx]

    # Response rate randomness - some partial responses
    if random.random() < 0.05:
        skip_dim = random.choice(['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness', 'CareerGrowth', 'Compensation', 'DiversityInclusion'])
        skip_q = random.choice([skip_dim, f'{skip_dim}_comment'])
        responses[skip_q] = np.nan

    if random.random() < 0.03:
        responses['overall_satisfaction'] = np.nan

    survey_data.append(responses)

survey_df = pd.DataFrame(survey_data)

comments_cols = [c for c in survey_df.columns if '_comment' in c]
for col in comments_cols:
    null_mask = survey_df[col].isna()
    if null_mask.any():
        pass

survey_df.to_csv('data/raw/survey_responses.csv', index=False)
print(f"Survey responses saved: {len(survey_df)} employees with {len(comments_cols)} comment fields")

print("\nColumns:", list(survey_df.columns))
print("\nSatisfaction distribution:")
print(survey_df['satisfaction_category'].value_counts())
print("\nMissing values:")
print(survey_df.isnull().sum()[survey_df.isnull().sum() > 0])


missing_indices = survey_df[survey_df['overall_satisfaction'].isna()].index
for idx in missing_indices:
    survey_df.loc[idx, 'overall_satisfaction'] = np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    dim_cols = ['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness', 'CareerGrowth', 'Compensation', 'DiversityInclusion']
    for dim in dim_cols:
        survey_df.loc[idx, dim] = survey_df.loc[idx, 'overall_satisfaction'] + np.random.normal(0, 0.3)
        survey_df.loc[idx, dim] = round(np.clip(survey_df.loc[idx, dim], 1.0, 5.0), 1)

    if survey_df.loc[idx, 'overall_satisfaction'] < 2.5:
        survey_df.loc[idx, 'satisfaction_category'] = 'Low'
    elif survey_df.loc[idx, 'overall_satisfaction'] < 3.5:
        survey_df.loc[idx, 'satisfaction_category'] = 'Medium'
    else:
        survey_df.loc[idx, 'satisfaction_category'] = 'High'

    survey_df.loc[idx, 'overall_satisfaction'] = round(survey_df.loc[idx, 'overall_satisfaction'], 1)

survey_df.to_csv('data/raw/survey_responses.csv', index=False)
print(f"\nAfter imputation - satisfaction distribution:")
print(survey_df['satisfaction_category'].value_counts())
print(f"Missing values remaining: {survey_df.isnull().sum().sum()}")
