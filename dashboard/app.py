import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter
import matplotlib.pyplot as plt
import re
import joblib

st.set_page_config(
    page_title="Employee Engagement Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    data = pd.read_csv('data/processed/cleaned_merged_data.csv')
    return data

@st.cache_data
def load_model():
    try:
        model = joblib.load('models/satisfaction_model.pkl')
        le = joblib.load('models/label_encoder.pkl')
        return model, le
    except:
        return None, None

@st.cache_data
def load_text_data():
    try:
        text_data = pd.read_csv('data/processed/data_with_text_features.csv')
        return text_data
    except:
        return None

data = load_data()
model, label_encoder = load_model()
text_data = load_text_data()

DIM_COLS = ['Engagement', 'WorkLifeBalance', 'ManagerEffectiveness',
            'CareerGrowth', 'Compensation', 'DiversityInclusion']

DIM_LABELS = {
    'Engagement': 'Engagement',
    'WorkLifeBalance': 'Work-Life Balance',
    'ManagerEffectiveness': 'Manager Effectiveness',
    'CareerGrowth': 'Career Growth',
    'Compensation': 'Compensation',
    'DiversityInclusion': 'Diversity & Inclusion',
}

SIDEBAR_LOGO = """
<div style="text-align: center; padding: 1rem 0;">
    <h1 style="color: #2c3e50; font-size: 1.5rem;">📊 Employee Engagement</h1>
    <p style="color: #7f8c8d; font-size: 0.85rem;">Survey Insights Dashboard</p>
</div>
"""

st.sidebar.markdown(SIDEBAR_LOGO, unsafe_allow_html=True)
st.sidebar.markdown("---")

st.sidebar.header("Filters")

all_depts = ['All'] + sorted(data['department'].unique().tolist())
selected_dept = st.sidebar.selectbox('Department', all_depts)

all_roles = ['All'] + sorted(data['role'].unique().tolist())
selected_role = st.sidebar.selectbox('Role', all_roles)

all_tenure = ['All'] + sorted(data['tenure'].unique().tolist())
selected_tenure = st.sidebar.selectbox('Tenure', all_tenure)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dashboard Features**")
st.sidebar.markdown("- Overall satisfaction metrics")
st.sidebar.markdown("- Department/role comparisons")
st.sidebar.markdown("- Dimension breakdowns")
st.sidebar.markdown("- Sentiment analysis")
st.sidebar.markdown("- Feature importance")

def filter_data(data, dept, role, tenure):
    filtered = data.copy()
    if dept != 'All':
        filtered = filtered[filtered['department'] == dept]
    if role != 'All':
        filtered = filtered[filtered['role'] == role]
    if tenure != 'All':
        filtered = filtered[filtered['tenure'] == tenure]
    return filtered

filtered = filter_data(data, selected_dept, selected_role, selected_tenure)

if text_data is not None:
    filtered_text = filter_data(text_data, selected_dept, selected_role, selected_tenure)

tab_overview, tab_dimensions, tab_segments, tab_sentiment, tab_model = st.tabs(
    ["📈 Overview", "📊 Dimension Analysis", "👥 Segment Analysis", "💬 Text & Sentiment", "🤖 Model Insights"]
)

# ============ TAB 1: OVERVIEW ============
with tab_overview:
    st.title("Employee Engagement Survey Dashboard")
    st.markdown(f"*Showing data for: {f'Department: {selected_dept}' if selected_dept != 'All' else 'All Departments'} | "
                f"{f'Role: {selected_role}' if selected_role != 'All' else 'All Roles'} | "
                f"{f'Tenure: {selected_tenure}' if selected_tenure != 'All' else 'All Tenures'}*")
    st.markdown(f"**Employees in view: {len(filtered)}**")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        avg_sat = filtered['overall_satisfaction'].mean()
        delta = avg_sat - data['overall_satisfaction'].mean()
        st.metric("Avg Satisfaction", f"{avg_sat:.2f}/5.0", f"{delta:+.2f} vs overall")

    with col2:
        pct_high = (filtered['satisfaction_category'] == 'High').mean() * 100
        delta_h = pct_high - (data['satisfaction_category'] == 'High').mean() * 100
        st.metric("% High Satisfaction", f"{pct_high:.1f}%", f"{delta_h:+.1f}% vs overall")

    with col3:
        pct_low = (filtered['satisfaction_category'] == 'Low').mean() * 100
        delta_l = pct_low - (data['satisfaction_category'] == 'Low').mean() * 100
        st.metric("% Low Satisfaction", f"{pct_low:.1f}%", f"{delta_l:+.1f}% vs overall")

    with col4:
        engagement_mean = filtered['Engagement'].mean()
        delta_e = engagement_mean - data['Engagement'].mean()
        st.metric("Avg Engagement", f"{engagement_mean:.2f}/5.0", f"{delta_e:+.2f} vs overall")

    st.markdown("---")

    col_left, col_right = st.columns([0.4, 0.6])

    with col_left:
        cat_order = ['High', 'Medium', 'Low']
        cat_counts = filtered['satisfaction_category'].value_counts()
        colors = {'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
        fig = go.Figure(data=[go.Pie(
            labels=cat_counts.index,
            values=cat_counts.values,
            marker=dict(colors=[colors[c] for c in cat_counts.index]),
            textinfo='label+percent',
            hole=0.4
        )])
        fig.update_layout(title_text="Satisfation Distribution", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        dim_means = filtered[DIM_COLS].mean().sort_values()
        colors_bar = ['#e74c3c' if v < 3.0 else '#f39c12' if v < 3.5 else '#2ecc71' for v in dim_means.values]
        fig = go.Figure(data=[go.Bar(
            x=dim_means.values,
            y=[DIM_LABELS[d] for d in dim_means.index],
            orientation='h',
            marker_color=colors_bar,
            text=dim_means.round(2),
            textposition='outside',
        )])
        fig.update_layout(
            title="Average Dimension Scores",
            xaxis=dict(title="Score (1-5)", range=[0, 5]),
            height=350,
            margin=dict(l=10, r=30, t=40, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Satisfaction by Dimension (Stacked)")
    dim_order = DIM_COLS
    fig = go.Figure()
    for i, dim in enumerate(dim_order):
        fig.add_trace(go.Box(
            y=filtered[dim],
            x=[dim] * len(filtered),
            name=DIM_LABELS[dim],
            boxmean='sd',
            marker_color=px.colors.qualitative.Set2[i],
        ))
    fig.update_layout(
        title="Distribution of Dimension Scores",
        yaxis=dict(title="Score", range=[0.5, 5.5]),
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

# ============ TAB 2: DIMENSION ANALYSIS ============
with tab_dimensions:
    st.title("Dimension-Level Analysis")

    selected_dim = st.selectbox(
        "Select Dimension", DIM_COLS, format_func=lambda x: DIM_LABELS[x]
    )

    col1, col2 = st.columns(2)

    with col1:
        avg_val = filtered[selected_dim].mean()
        overall_avg = data[selected_dim].mean()
        fig = go.Figure()
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=avg_val,
            delta={'reference': overall_avg, 'relative': True},
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Avg {DIM_LABELS[selected_dim]}"},
            gauge={
                'axis': {'range': [1, 5]},
                'bar': {'color': '#3498db'},
                'steps': [
                    {'range': [1, 2], 'color': '#e74c3c'},
                    {'range': [2, 3], 'color': '#f39c12'},
                    {'range': [3, 4], 'color': '#f1c40f'},
                    {'range': [4, 5], 'color': '#2ecc71'},
                ],
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dept_scores = filtered.groupby('department')[selected_dim].mean().sort_values()
        fig = go.Figure(data=[go.Bar(
            x=dept_scores.values,
            y=dept_scores.index,
            orientation='h',
            marker_color='#3498db',
            text=dept_scores.round(2),
            textposition='outside',
        )])
        fig.update_layout(
            title=f"{DIM_LABELS[selected_dim]} by Department",
            xaxis=dict(title="Score", range=[0, 5]),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Likert-Style Distribution")
    dim_bins = [1, 2, 3, 4, 5]
    dim_labels = ['1 - Very Low', '2 - Low', '3 - Neutral', '4 - High', '5 - Very High']
    hist, edges = np.histogram(filtered[selected_dim], bins=dim_bins + [5.5])
    fig = go.Figure(data=[go.Bar(
        x=dim_labels[:len(hist)],
        y=hist,
        marker=dict(
            color=['#e74c3c', '#e67e22', '#f39c12', '#27ae60', '#2ecc71'],
            line=dict(color='white', width=2)
        ),
        text=hist,
        textposition='outside',
    )])
    fig.update_layout(
        title=f"Response Distribution for {DIM_LABELS[selected_dim]}",
        xaxis_title="Rating",
        yaxis_title="Number of Responses",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Gap Analysis: Dimension vs Personal Average")
    filtered['personal_avg'] = filtered[DIM_COLS].mean(axis=1)
    gaps = {}
    for dim in DIM_COLS:
        gaps[dim] = (filtered[dim] - filtered['personal_avg']).mean()
    gap_series = pd.Series(gaps).sort_values()
    gap_colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in gap_series.values]
    fig = go.Figure(data=[go.Bar(
        x=gap_series.values,
        y=[DIM_LABELS[d] for d in gap_series.index],
        orientation='h',
        marker_color=gap_colors,
        text=gap_series.round(3),
        textposition='outside',
    )])
    fig.add_vline(x=0, line_width=2, line_dash="dash", line_color="black")
    fig.update_layout(
        title="Average Gap from Personal Mean (selected filter)",
        xaxis=dict(title="Gap"),
        height=350
    )
    st.plotly_chart(fig, use_container_width=True)

# ============ TAB 3: SEGMENT ANALYSIS ============
with tab_segments:
    st.title("Segment Analysis")

    seg_choice = st.radio("Compare by:", ['department', 'role', 'tenure', 'age_group', 'gender'],
                          horizontal=True, index=0)

    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=[DIM_LABELS[d] for d in DIM_COLS],
                        vertical_spacing=0.12)

    for i, dim in enumerate(DIM_COLS):
        row, col = divmod(i, 3)
        seg_means = data.groupby(seg_choice)[dim].mean().sort_values()
        colors_seq = px.colors.qualitative.Set2[:len(seg_means)]
        fig.add_trace(
            go.Bar(x=seg_means.index, y=seg_means.values,
                   marker_color=colors_seq, name=dim,
                   showlegend=False, text=seg_means.round(2),
                   textposition='outside'),
            row=row + 1, col=col + 1
        )

    fig.update_layout(
        title_text=f"Dimension Scores by {seg_choice.title()}",
        height=600,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Satisfaction Category Cross-Tabulation")
    ct = pd.crosstab(
        data[seg_choice],
        data['satisfaction_category'],
        normalize='index'
    ) * 100

    fig = go.Figure()
    categories = ['High', 'Medium', 'Low']
    colors_ct = {'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
    for cat in categories:
        fig.add_trace(go.Bar(
            name=cat,
            x=ct.index,
            y=ct[cat].values,
            marker_color=colors_ct[cat],
            text=ct[cat].round(1).astype(str) + '%',
        ))
    fig.update_layout(
        barmode='stack',
        title=f"Satisfaction Category Distribution by {seg_choice.title()}",
        xaxis_title=seg_choice.title(),
        yaxis_title="Percentage",
        height=450
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Top/Bottom Rankings")
    col_left, col_right = st.columns(2)
    with col_left:
        top_dept = data.groupby('department')['overall_satisfaction'].mean().sort_values(ascending=False)
        st.subheader("Top Departments")
        for i, (dept, score) in enumerate(top_dept.head(3).items(), 1):
            st.markdown(f"**{i}. {dept}** - {score:.2f}/5.0")

    with col_right:
        bottom_dept = data.groupby('department')['overall_satisfaction'].mean().sort_values()
        st.subheader("Needs Improvement")
        for i, (dept, score) in enumerate(bottom_dept.head(3).items(), 1):
            st.markdown(f"**{i}. {dept}** - {score:.2f}/5.0")

# ============ TAB 4: TEXT & SENTIMENT ============
with tab_sentiment:
    st.title("Text Analytics & Sentiment")

    if text_data is not None:
        compound_cols = [c for c in text_data.columns if '_sentiment_compound' in c]

        if compound_cols:
            label_cols = [c for c in text_data.columns if '_sentiment_label' in c and '_encoded' not in c]

            sent_dim = st.selectbox("Select comment dimension",
                                    [c.replace('_comment', '') for c in data.columns if '_comment' in c],
                                    format_func=lambda x: DIM_LABELS.get(x, x))

            label_col = f'{sent_dim}_sentiment_label'

            if label_col in text_data.columns:
                col1, col2 = st.columns(2)

                with col1:
                    counts = text_data[label_col].value_counts()
                    colors_sent = {'positive': '#2ecc71', 'neutral': '#f39c12', 'negative': '#e74c3c'}
                    fig = go.Figure(data=[go.Pie(
                        labels=counts.index,
                        values=counts.values,
                        marker=dict(colors=[colors_sent.get(c, '#95a5a6') for c in counts.index]),
                        textinfo='label+percent',
                        hole=0.3
                    )])
                    fig.update_layout(title=f"Sentiment: {DIM_LABELS.get(sent_dim, sent_dim)}", height=350)
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    sat_labels = ['Low', 'Medium', 'High']
                    sent_by_sat = []
                    for sat in sat_labels:
                        mask = text_data['satisfaction_category'] == sat
                        if mask.any():
                            sent_by_sat.append(
                                text_data.loc[mask, f'{sent_dim}_sentiment_compound'].mean()
                            )
                    fig = go.Figure(data=[go.Bar(
                        x=sat_labels,
                        y=sent_by_sat,
                        marker_color=['#e74c3c', '#f39c12', '#2ecc71'],
                        text=[f'{v:.3f}' for v in sent_by_sat],
                        textposition='outside',
                    )])
                    fig.update_layout(
                        title="Sentiment Score by Satisfaction",
                        yaxis=dict(title="Avg Sentiment Compound", range=[-0.5, 0.8]),
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Sentiment Across All Dimensions")
            compound_values = []
            col_names = []
            for col in compound_cols:
                dim_name = col.replace('_sentiment_compound', '')
                compound_values.append(text_data[col].mean())
                col_names.append(DIM_LABELS.get(dim_name, dim_name))

            fig = go.Figure(data=[go.Bar(
                x=col_names,
                y=compound_values,
                marker_color=['#2ecc71' if v > 0.05 else '#f39c12' if v > -0.05 else '#e74c3c' for v in compound_values],
                text=[f'{v:.3f}' for v in compound_values],
                textposition='outside',
            )])
            fig.update_layout(
                title="Average Sentiment Compound Score by Dimension",
                yaxis=dict(title="Compound Score", range=[-0.5, 0.8]),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Key Terms by Satisfaction (from TF-IDF)")
            tfidf_cols = [c for c in text_data.columns if 'tfidf_' in c]
            if tfidf_cols:
                sat_groups = text_data.groupby('satisfaction_category')[tfidf_cols].mean()
                top_n = st.slider("Number of top terms per category", 5, 20, 10)

                col1, col2, col3 = st.columns(3)
                for idx, (col, sat) in enumerate(zip([col1, col2, col3], ['High', 'Medium', 'Low'])):
                    with col:
                        st.subheader(f"{sat} Satisfaction")
                        if sat in sat_groups.index:
                            top_terms = sat_groups.loc[sat].sort_values(ascending=False).head(top_n)
                            terms_display = {k.replace('tfidf_', ''): f"{v:.4f}" for k, v in top_terms.items()}
                            for term, score in terms_display.items():
                                st.markdown(f"- **{term}**: {score}")
        else:
            st.info("No sentiment data available. Run the text analytics pipeline first.")
    else:
        st.info("No text feature data loaded. Run text_analytics.py to generate text features.")

# ============ TAB 5: MODEL INSIGHTS ============
with tab_model:
    st.title("Predictive Model Insights")

    if model is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Algorithm", "Random Forest")
        with col2:
            st.metric("Test F1 Score", "0.8787")
        with col3:
            st.metric("Test Accuracy", "88.00%")

        st.markdown("### Model Performance")
        perf_data = pd.DataFrame({
            'Class': ['High', 'Low', 'Medium'],
            'Precision': [0.85, 0.88, 0.89],
            'Recall': [0.76, 0.88, 0.92],
            'F1-Score': [0.80, 0.88, 0.91],
        })

        fig = go.Figure()
        for metric in ['Precision', 'Recall', 'F1-Score']:
            fig.add_trace(go.Bar(
                name=metric,
                x=perf_data['Class'],
                y=perf_data[metric],
                text=perf_data[metric].round(3),
                textposition='outside',
            ))
        fig.update_layout(
            title="Per-Class Model Performance",
            barmode='group',
            yaxis=dict(title="Score", range=[0, 1]),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Confusion Matrix (Test Set)")
        cm = np.array([[22, 0, 7], [0, 15, 2], [4, 2, 73]])
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['High', 'Low', 'Medium'],
            y=['High', 'Low', 'Medium'],
            text=cm,
            texttemplate="%{text}",
            colorscale='Greens',
            hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>'
        ))
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Top Predictive Features")
        feature_data = pd.DataFrame({
            'Feature': ['Positive Work Environment', 'Avg Dimension Score', 'Support Systems',
                        'Personal Fulfillment', 'Diversity & Inclusion', 'Work-Life Balance',
                        'Engagement', 'Compensation', 'Career Growth', 'Manager Effectiveness'],
            'Importance': [0.111, 0.103, 0.102, 0.101, 0.058, 0.057, 0.049, 0.043, 0.042, 0.041]
        })

        fig = go.Figure(data=[go.Bar(
            x=feature_data['Importance'].values[::-1],
            y=feature_data['Feature'].values[::-1],
            orientation='h',
            marker_color='#2ecc71',
            text=feature_data['Importance'].values[::-1].round(3),
            textposition='outside',
        )])
        fig.update_layout(
            title="Top 10 Feature Importances",
            xaxis=dict(title="Importance"),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Key Takeaways from the Model")
        st.markdown("""
        - **Composite scores** (Positive Work Environment, Support Systems) are the strongest predictors
        - **Diversity & Inclusion** and **Work-Life Balance** are the most predictive individual dimensions
        - The model generalizes well (CV gap < 0.05 between train and test)
        - Demographic features have low importance, indicating consistent satisfaction patterns across segments
        - Text sentiment adds marginal predictive value beyond numerical ratings
        """)
    else:
        st.info("No trained model found. Run modeling.py to train the prediction model.")

st.sidebar.markdown("---")
st.sidebar.markdown("**Data Summary**")
st.sidebar.markdown(f"- Total employees: {len(data)}")
st.sidebar.markdown(f"- Departments: {data['department'].nunique()}")
st.sidebar.markdown(f"- Filtered view: {len(filtered)}")

st.sidebar.markdown("---")
st.sidebar.markdown("*Employee Engagement Dashboard v1.0*")
