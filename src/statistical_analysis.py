import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import kruskal, f_oneway, chi2_contingency, shapiro, levene
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')


def check_normality(data, group_col, value_col):
    groups = [g[value_col].dropna().values for _, g in data.groupby(group_col) if len(g) > 3]
    results = []
    for i, g in enumerate(groups):
        if len(g) >= 3:
            stat, p = shapiro(g[:min(5000, len(g))])
            results.append({'group': f'Group {i}', 'statistic': stat, 'p_value': p,
                           'normal': p > 0.05})
    return results


def check_homogeneity(data, group_col, value_col):
    groups = [g[value_col].dropna().values for _, g in data.groupby(group_col) if len(g) > 2]
    if len(groups) >= 2:
        stat, p = levene(*groups)
        return {'statistic': stat, 'p_value': p, 'homogeneous': p > 0.05}
    return None


def perform_anova(data, group_col, value_col):
    groups = [g[value_col].dropna().values for _, g in data.groupby(group_col) if len(g) > 2]

    if len(groups) < 2:
        return None

    normality = check_normality(data, group_col, value_col)
    homog = check_homogeneity(data, group_col, value_col)

    all_normal = all(r['normal'] for r in normality) if normality else False
    all_homog = homog['homogeneous'] if homog else False

    if all_normal and all_homog:
        f_stat, p_val = f_oneway(*groups)
        test_used = "ANOVA (parametric)"
    else:
        f_stat, p_val = kruskal(*groups)
        test_used = "Kruskal-Wallis (non-parametric)"

    n_total = sum(len(g) for g in groups)
    k = len(groups)
    df_between = k - 1
    df_within = n_total - k

    all_values = np.concatenate(groups)
    grand_mean = np.mean(all_values)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = sum((v - grand_mean) ** 2 for v in all_values)
    eta_sq = ss_between / ss_total if ss_total > 0 else 0

    group_means = {name: data[data[group_col] == name][value_col].mean()
                   for name in data[group_col].unique()}

    return {
        'test': test_used,
        'statistic': f_stat,
        'p_value': p_val,
        'significant': p_val < 0.05,
        'effect_size': eta_sq,
        'effect_interpretation': interpret_effect_size(eta_sq),
        'normality_assumed': all_normal if normality else False,
        'homogeneity_assumed': all_homog if homog else False,
        'degrees_of_freedom': (df_between, df_within),
        'group_means': group_means,
        'groups_tested': len(groups),
        'total_samples': n_total,
    }


def interpret_effect_size(eta_sq):
    if eta_sq < 0.01:
        return "Negligible"
    elif eta_sq < 0.06:
        return "Small"
    elif eta_sq < 0.14:
        return "Medium"
    else:
        return "Large"


def perform_posthoc(data, group_col, value_col):
    result = perform_anova(data, group_col, value_col)
    if result is None:
        return None

    if result['significant'] and result['normality_assumed'] and result['homogeneity_assumed']:
        try:
            tukey = pairwise_tukeyhsd(data[value_col], data[group_col], alpha=0.05)
            return pd.DataFrame(data={
                'group1': tukey.groupsunique[tukey.pairindices[:, 0]],
                'group2': tukey.groupsunique[tukey.pairindices[:, 1]],
                'meandiff': tukey.meandiffs,
                'p_adj': tukey.pvalues,
                'reject': tukey.reject,
            })
        except:
            pass
    return None


def chi_square_test(data, col1, col2):
    cont = pd.crosstab(data[col1], data[col2])
    chi2, p, dof, expected = chi2_contingency(cont)
    n = cont.values.sum()
    cramer_v = np.sqrt(chi2 / (n * (min(cont.shape) - 1))) if n * (min(cont.shape) - 1) > 0 else 0
    return {
        'chi2': chi2,
        'p_value': p,
        'dof': dof,
        'cramers_v': cramer_v,
        'significant': p < 0.05,
        'effect_interpretation': interpret_cramers_v(cramer_v),
        'contingency_table': cont,
        'expected_table': pd.DataFrame(expected, index=cont.index, columns=cont.columns),
    }


def interpret_cramers_v(v):
    if v < 0.1:
        return "Negligible"
    elif v < 0.3:
        return "Small"
    elif v < 0.5:
        return "Medium"
    else:
        return "Large"


def correlation_analysis(df, columns):
    corr = df[columns].corr()
    p_vals = pd.DataFrame(np.ones_like(corr), index=corr.index, columns=corr.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            r, p = stats.pearsonr(df[columns[i]].dropna(), df[columns[j]].dropna())
            p_vals.iloc[i, j] = p
            p_vals.iloc[j, i] = p
    return corr, p_vals


def run_full_analysis(data):
    print("=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)

    dim_cols = ['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness',
                'CareerGrowth', 'Compensation', 'DiversityInclusion']
    cat_cols = ['department', 'role', 'tenure', 'age_group', 'gender']

    results = {}

    print("\n--- Testing Satisfaction across employee segments ---")
    for cat in cat_cols:
        print(f"\n  Analyzing: {cat}")
        for dim in ['overall_satisfaction'] + dim_cols:
            try:
                res = perform_anova(data, cat, dim)
                if res:
                    key = f"{dim} by {cat}"
                    results[key] = res
                    sig = "SIGNIFICANT" if res['significant'] else "not significant"
                    print(f"    {dim}: {res['test']} p={res['p_value']:.4f} ({sig}), "
                          f"effect={res['effect_size']:.3f} ({res['effect_interpretation']})")
            except Exception as e:
                pass

    print("\n\n--- Correlation Analysis ---")
    corr_cols = dim_cols + ['overall_satisfaction']
    corr, p_vals = correlation_analysis(data, corr_cols)
    print("\nCorrelation Matrix:")
    print(corr.round(3))

    print("\nSignificant correlations (p<0.05):")
    for i in range(len(corr_cols)):
        for j in range(i+1, len(corr_cols)):
            if p_vals.iloc[i, j] < 0.05:
                print(f"  {corr_cols[i]} vs {corr_cols[j]}: r={corr.iloc[i, j]:.3f}, p={p_vals.iloc[i, j]:.4f}")

    print("\n\n--- Chi-Square Tests ---")
    chi_results = {}
    for i in range(len(cat_cols)):
        for j in range(i+1, len(cat_cols)):
            try:
                res = chi_square_test(data, cat_cols[i], cat_cols[j])
                key = f"{cat_cols[i]} vs {cat_cols[j]}"
                chi_results[key] = res
                sig = "SIGNIFICANT" if res['significant'] else "not significant"
                print(f"  {key}: chi2={res['chi2']:.2f}, p={res['p_value']:.4f} ({sig}), "
                      f"Cramer's V={res['cramers_v']:.3f} ({res['effect_interpretation']})")
            except Exception as e:
                pass

    results['correlation'] = {'matrix': corr, 'p_values': p_vals}
    results['chi_square'] = chi_results

    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")

    return results


if __name__ == '__main__':
    data = pd.read_csv('data/processed/cleaned_merged_data.csv')
    run_full_analysis(data)
