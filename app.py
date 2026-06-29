import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    .main { background: #0a0f1e; }
    
    .metric-card {
        background: linear-gradient(135deg, #0d1b3e 0%, #1a2a5e 100%);
        border: 1px solid #2a3f7a;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,80,255,0.12);
    }
    .metric-card .label {
        color: #8899cc;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .metric-card .value {
        color: #e0eaff;
        font-size: 28px;
        font-weight: 700;
    }
    .metric-card .sub {
        color: #5577bb;
        font-size: 11px;
        margin-top: 4px;
    }
    
    .risk-low  { background: linear-gradient(135deg, #0a2a1a, #0d3d22); border: 1px solid #1a6b35; }
    .risk-med  { background: linear-gradient(135deg, #2a1a00, #3d2800); border: 1px solid #6b4500; }
    .risk-high { background: linear-gradient(135deg, #2a0a0a, #3d0d0d); border: 1px solid #6b1a1a; }
    
    .section-title {
        color: #7aa3ff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        padding: 6px 0 12px 0;
        border-bottom: 1px solid #1e2d5a;
        margin-bottom: 16px;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #1a44cc, #2255ee);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2255ee, #3366ff);
        box-shadow: 0 4px 15px rgba(50,100,255,0.4);
    }
    
    div[data-testid="stSidebar"] {
        background: #060c1c;
        border-right: 1px solid #1a2a4a;
    }
    
    .stSlider > div > div { background: #1a2a5e; }
    .stSelectbox > div > div { background: #0d1b3e; border: 1px solid #2a3f7a; border-radius: 8px; }
    
    h1, h2, h3 { color: #c0d4ff !important; }
    
    .gauge-label {
        text-align: center;
        color: #8899cc;
        font-size: 13px;
        font-weight: 500;
        margin-top: -10px;
    }
    
    .insight-box {
        background: #0d1b3e;
        border-left: 3px solid #3366ff;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        color: #a0b8e8;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data & Model Loading ────────────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('European_Bank.csv')
    df.drop(columns=['Year', 'CustomerId', 'Surname'], inplace=True)
    df_enc = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=False)
    df_enc['Balance_Salary_Ratio'] = df_enc['Balance'] / (df_enc['EstimatedSalary'] + 1)
    df_enc['Product_Density'] = df_enc['NumOfProducts'] / (df_enc['Tenure'] + 1)
    df_enc['Engagement_Product'] = df_enc['IsActiveMember'] * df_enc['NumOfProducts']
    df_enc['Age_Tenure'] = df_enc['Age'] * df_enc['Tenure']
    return df, df_enc

@st.cache_resource
def train_models(df_enc):
    X = df_enc.drop('Exited', axis=1)
    y = df_enc['Exited']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': (LogisticRegression(max_iter=500, random_state=42), True),
        'Decision Tree':       (DecisionTreeClassifier(random_state=42), False),
        'Random Forest':       (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), False),
        'Gradient Boosting':   (GradientBoostingClassifier(n_estimators=100, random_state=42), False),
    }
    
    trained = {}
    metrics = {}
    for name, (m, needs_scale) in models.items():
        Xtr = X_train_sc if needs_scale else X_train
        Xte = X_test_sc  if needs_scale else X_test
        m.fit(Xtr, y_train)
        yp = m.predict(Xte)
        yprob = m.predict_proba(Xte)[:,1]
        metrics[name] = {
            'Accuracy':  round(accuracy_score(y_test, yp), 4),
            'Precision': round(precision_score(y_test, yp), 4),
            'Recall':    round(recall_score(y_test, yp), 4),
            'F1-Score':  round(f1_score(y_test, yp), 4),
            'ROC-AUC':   round(roc_auc_score(y_test, yprob), 4),
        }
        trained[name] = (m, needs_scale)
    
    best_model = trained['Gradient Boosting'][0]
    fi = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    
    return trained, metrics, scaler, X_train, X_test, y_train, y_test, list(X.columns), fi, X_test_sc

df_raw, df_enc = load_and_preprocess()
trained, metrics, scaler, X_train, X_test, y_train, y_test, feature_cols, feat_imp, X_test_sc = train_models(df_enc)

# ─── Sidebar Navigation ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Churn Intelligence")
    st.markdown("*European Central Bank · 2025*")
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Overview & EDA",
        "🤖 Model Performance",
        "🎯 Risk Calculator",
        "🔍 Feature Insights",
        "🔬 What-If Simulator"
    ])
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(f"🗂 10,000 customers")
    st.markdown(f"⚠️ 20.4% churn rate")
    st.markdown(f"✅ Best model: Gradient Boosting")
    st.markdown(f"📈 ROC-AUC: **0.8679**")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW & EDA
# ════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview & EDA":
    st.markdown("# 📊 Exploratory Data Analysis")
    st.markdown("*European Bank Customer Churn Dataset — 10,000 records*")
    
    # KPI row
    churned = df_raw['Exited'].sum()
    retained = len(df_raw) - churned
    avg_age_churn = df_raw[df_raw['Exited']==1]['Age'].mean()
    avg_bal_churn = df_raw[df_raw['Exited']==1]['Balance'].mean()
    
    c1,c2,c3,c4 = st.columns(4)
    for col, label, value, sub in [
        (c1, "Total Customers", "10,000", ""),
        (c2, "Churned", f"{churned:,}", f"{churned/100:.1f}% churn rate"),
        (c3, "Avg Age (Churned)", f"{avg_age_churn:.1f}", "vs 38.2 retained"),
        (c4, "Avg Balance (Churned)", f"${avg_bal_churn:,.0f}", "vs $72,745 retained"),
    ]:
        col.markdown(f"""<div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="sub">{sub}</div>
        </div>""", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn by Geography
        geo_churn = df_raw.groupby('Geography')['Exited'].agg(['sum','count'])
        geo_churn['rate'] = geo_churn['sum'] / geo_churn['count'] * 100
        fig = px.bar(geo_churn.reset_index(), x='Geography', y='rate',
                     color='rate', color_continuous_scale='Blues',
                     title='Churn Rate by Geography (%)',
                     labels={'rate': 'Churn Rate (%)'},
                     template='plotly_dark')
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          coloraxis_showscale=False, title_font_color='#c0d4ff')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Age distribution by churn
        fig = px.histogram(df_raw, x='Age', color='Exited', barmode='overlay',
                           color_discrete_map={0:'#3366ff', 1:'#ff4444'},
                           title='Age Distribution: Churned vs Retained',
                           labels={'Exited': 'Churned'},
                           template='plotly_dark', nbins=30)
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff')
        newnames = {'0':'Retained', '1':'Churned'}
        fig.for_each_trace(lambda t: t.update(name=newnames[t.name]))
        st.plotly_chart(fig, use_container_width=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        # NumOfProducts churn rate
        prod_churn = df_raw.groupby('NumOfProducts')['Exited'].mean().reset_index()
        prod_churn.columns = ['NumOfProducts', 'ChurnRate']
        fig = px.bar(prod_churn, x='NumOfProducts', y='ChurnRate',
                     title='Churn Rate by Number of Products',
                     color='ChurnRate', color_continuous_scale='RdYlGn_r',
                     template='plotly_dark')
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          coloraxis_showscale=False, title_font_color='#c0d4ff')
        st.plotly_chart(fig, use_container_width=True)
    
    with col4:
        # Balance box by churn
        fig = px.box(df_raw, x='Exited', y='Balance',
                     color='Exited', color_discrete_map={0:'#3366ff', 1:'#ff4444'},
                     title='Balance Distribution by Churn Status',
                     labels={'Exited': 'Churned (1=Yes)'},
                     template='plotly_dark')
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff')
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.markdown("### Correlation with Churn")
    corr_cols = ['CreditScore','Age','Tenure','Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary','Exited']
    corr = df_raw[corr_cols].corr()['Exited'].drop('Exited').sort_values()
    fig = px.bar(x=corr.values, y=corr.index, orientation='h',
                 color=corr.values, color_continuous_scale='RdBu',
                 title='Feature Correlation with Churn (Exited)',
                 template='plotly_dark')
    fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                      coloraxis_showscale=False, title_font_color='#c0d4ff',
                      height=350)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""<div class="insight-box">
    📌 <strong>Key EDA Findings:</strong> Germany has the highest churn rate (~32%). 
    Customers aged 40–60 churn significantly more. 
    Customers with 3–4 products show near-100% churn — likely due to product overload or dissatisfaction. 
    IsActiveMember is a strong negative predictor of churn.
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("# 🤖 Model Performance Comparison")
    
    metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={'index':'Model'})
    
    # Metrics table
    st.markdown("### Evaluation Metrics (Test Set — 2,000 customers)")
    
    def highlight_best(df):
        styled = df.copy()
        for col in ['Accuracy','Precision','Recall','F1-Score','ROC-AUC']:
            max_val = df[col].max()
            styled[col] = df[col].apply(lambda x: f"**{x}**" if x == max_val else str(x))
        return styled
    
    st.dataframe(metrics_df.style.background_gradient(
        subset=['Accuracy','Precision','Recall','F1-Score','ROC-AUC'],
        cmap='Blues'), use_container_width=True, hide_index=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Grouped bar
        metrics_melt = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
        fig = px.bar(metrics_melt, x='Metric', y='Score', color='Model',
                     barmode='group', title='All Models — All Metrics',
                     template='plotly_dark',
                     color_discrete_sequence=['#3366ff','#66aaff','#99ccff','#cc88ff'])
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff', yaxis_range=[0,1])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # ROC Curve (best model)
        gb_model = trained['Gradient Boosting'][0]
        y_prob_gb = gb_model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_prob_gb)
        auc_val = roc_auc_score(y_test, y_prob_gb)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                  name=f'Gradient Boosting (AUC={auc_val:.4f})',
                                  line=dict(color='#3366ff', width=2.5)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                  name='Random Baseline',
                                  line=dict(color='#444', dash='dash')))
        fig.update_layout(title='ROC Curve — Gradient Boosting',
                          xaxis_title='False Positive Rate',
                          yaxis_title='True Positive Rate',
                          template='plotly_dark',
                          paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff')
        st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix
    st.markdown("### Confusion Matrix — Gradient Boosting")
    y_pred_gb = gb_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_gb)
    fig = px.imshow(cm, text_auto=True,
                    x=['Predicted: Retained','Predicted: Churned'],
                    y=['Actual: Retained','Actual: Churned'],
                    color_continuous_scale='Blues', template='plotly_dark',
                    title='Confusion Matrix')
    fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                      title_font_color='#c0d4ff', coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""<div class="insight-box">
    🏆 <strong>Best Model: Gradient Boosting</strong> — Achieves highest F1-Score (0.6082) and ROC-AUC (0.8679), 
    making it the best balance between catching true churners and avoiding false alarms. 
    Selected as the production model for the risk calculator.
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3: RISK CALCULATOR
# ════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Risk Calculator":
    st.markdown("# 🎯 Customer Churn Risk Calculator")
    st.markdown("*Enter customer details to generate an AI-powered churn probability score*")
    
    col_form, col_result = st.columns([1, 1])
    
    with col_form:
        st.markdown('<div class="section-title">Customer Profile</div>', unsafe_allow_html=True)
        
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", 18, 92, 40)
        credit_score = st.slider("Credit Score", 300, 850, 650)
        tenure = st.slider("Tenure (Years)", 0, 10, 5)
        balance = st.number_input("Account Balance ($)", 0.0, 300000.0, 80000.0, step=1000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Has Credit Card", ["Yes", "No"])
        is_active = st.selectbox("Is Active Member", ["Yes", "No"])
        salary = st.number_input("Estimated Annual Salary ($)", 0.0, 250000.0, 100000.0, step=1000.0)
        
        predict_btn = st.button("🔮 Calculate Churn Risk")
    
    with col_result:
        if predict_btn:
            # Build input row
            inp = {
                'CreditScore': credit_score,
                'Age': age,
                'Tenure': tenure,
                'Balance': balance,
                'NumOfProducts': num_products,
                'HasCrCard': 1 if has_cr_card == "Yes" else 0,
                'IsActiveMember': 1 if is_active == "Yes" else 0,
                'EstimatedSalary': salary,
                'Geography_France': 1 if geography == "France" else 0,
                'Geography_Germany': 1 if geography == "Germany" else 0,
                'Geography_Spain': 1 if geography == "Spain" else 0,
                'Gender_Female': 1 if gender == "Female" else 0,
                'Gender_Male': 1 if gender == "Male" else 0,
            }
            inp['Balance_Salary_Ratio'] = balance / (salary + 1)
            inp['Product_Density'] = num_products / (tenure + 1)
            inp['Engagement_Product'] = (1 if is_active == "Yes" else 0) * num_products
            inp['Age_Tenure'] = age * tenure
            
            X_inp = pd.DataFrame([inp])[feature_cols]
            gb_model = trained['Gradient Boosting'][0]
            prob = gb_model.predict_proba(X_inp)[0][1]
            prob_pct = prob * 100
            
            # Risk level
            if prob < 0.3:
                risk_label, risk_class, risk_color = "LOW RISK", "risk-low", "#22cc66"
            elif prob < 0.6:
                risk_label, risk_class, risk_color = "MEDIUM RISK", "risk-med", "#ffaa22"
            else:
                risk_label, risk_class, risk_color = "HIGH RISK", "risk-high", "#ff4444"
            
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Churn Probability (%)", 'font': {'color': '#c0d4ff', 'size': 16}},
                number={'suffix': '%', 'font': {'color': risk_color, 'size': 40}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#8899cc'},
                    'bar': {'color': risk_color, 'thickness': 0.25},
                    'bgcolor': '#0d1b3e',
                    'bordercolor': '#2a3f7a',
                    'steps': [
                        {'range': [0, 30], 'color': '#0a2a1a'},
                        {'range': [30, 60], 'color': '#2a1a00'},
                        {'range': [60, 100], 'color': '#2a0a0a'},
                    ],
                    'threshold': {'line': {'color': risk_color, 'width': 3}, 'value': prob_pct}
                }
            ))
            fig.update_layout(paper_bgcolor='#0d1b3e', height=280,
                              font={'color': '#c0d4ff'})
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""<div class="metric-card {risk_class}">
                <div class="label">Risk Level</div>
                <div class="value" style="color:{risk_color}">{risk_label}</div>
                <div class="sub">Churn probability: {prob_pct:.1f}%</div>
            </div>""", unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Recommendations
            st.markdown('<div class="section-title">Retention Recommendations</div>', unsafe_allow_html=True)
            recs = []
            if age > 45: recs.append("🎯 Target with senior loyalty program — age is top churn driver")
            if num_products >= 3: recs.append("⚠️ Review product bundle — 3+ products linked to high churn")
            if is_active == "No": recs.append("📱 Re-engagement campaign needed — inactive members churn 2× more")
            if geography == "Germany": recs.append("🌍 Germany segment: apply regional retention offer")
            if balance > 100000: recs.append("💰 High-value customer — prioritize personal relationship manager")
            if not recs: recs.append("✅ Customer profile shows low churn risk — maintain standard engagement")
            
            for rec in recs:
                st.markdown(f'<div class="insight-box">{rec}</div>', unsafe_allow_html=True)
        else:
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.info("👈 Fill in the customer profile on the left and click **Calculate Churn Risk** to generate a prediction.")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 4: FEATURE INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Feature Insights":
    st.markdown("# 🔍 Feature Importance & Churn Drivers")
    
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        # Feature importance bar
        fi_df = feat_imp.reset_index()
        fi_df.columns = ['Feature', 'Importance']
        fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                     color='Importance', color_continuous_scale='Blues',
                     title='Feature Importance — Gradient Boosting Model',
                     template='plotly_dark')
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          coloraxis_showscale=False, title_font_color='#c0d4ff',
                          yaxis={'categoryorder': 'total ascending'},
                          height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div class="section-title">Driver Analysis</div>', unsafe_allow_html=True)
        drivers = [
            ("Age", "38.7%", "Older customers (40–60) churn significantly more, suggesting life-stage banking needs aren't met."),
            ("NumOfProducts", "28.8%", "Customers with 3–4 products have ~80–100% churn — over-bundling is counterproductive."),
            ("Engagement×Product", "6.8%", "Active members with more products churn less — engagement multiplies product value."),
            ("Balance", "6.2%", "Higher balance customers are more likely to churn — possibly seeking better rates elsewhere."),
            ("IsActiveMember", "5.6%", "Active membership is a strong retention signal; inactive members are 2× more likely to churn."),
            ("Geography_Germany", "5.4%", "German customers churn at ~32% vs 16% for France/Spain — regional strategy needed."),
        ]
        for feat, pct, desc in drivers:
            st.markdown(f"""<div class="metric-card" style="text-align:left; margin-bottom:10px; padding:12px 16px">
                <span style="color:#7aa3ff;font-weight:700">{feat}</span>
                <span style="float:right;color:#ffaa33;font-weight:700">{pct}</span>
                <br><span style="color:#8899cc;font-size:12px">{desc}</span>
            </div>""", unsafe_allow_html=True)
    
    # Churn rate by IsActiveMember
    st.markdown("### Active vs Inactive Member Churn")
    c1, c2 = st.columns(2)
    
    with c1:
        act_churn = df_raw.groupby('IsActiveMember')['Exited'].mean().reset_index()
        act_churn['Label'] = act_churn['IsActiveMember'].map({0:'Inactive', 1:'Active'})
        fig = px.pie(act_churn, names='Label', values='Exited',
                     color_discrete_map={'Active':'#3366ff','Inactive':'#ff4444'},
                     title='Churn Share: Active vs Inactive',
                     template='plotly_dark', hole=0.5)
        fig.update_layout(paper_bgcolor='#0d1b3e', title_font_color='#c0d4ff')
        st.plotly_chart(fig, use_container_width=True)
    
    with c2:
        gender_churn = df_raw.groupby(['Gender','Exited']).size().reset_index(name='Count')
        fig = px.bar(gender_churn, x='Gender', y='Count', color='Exited',
                     color_discrete_map={0:'#3366ff', 1:'#ff4444'},
                     barmode='group', title='Churn Count by Gender',
                     template='plotly_dark', labels={'Exited':'Churned'})
        fig.update_layout(paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff')
        newnames = {0:'Retained', 1:'Churned'}
        fig.for_each_trace(lambda t: t.update(name=str(newnames.get(int(t.name), t.name))))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 5: WHAT-IF SIMULATOR
# ════════════════════════════════════════════════════════════════════════════
elif page == "🔬 What-If Simulator":
    st.markdown("# 🔬 What-If Scenario Simulator")
    st.markdown("*Adjust customer engagement parameters and observe churn probability changes in real time*")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown('<div class="section-title">Base Customer Profile</div>', unsafe_allow_html=True)
        geo_sim = st.selectbox("Geography", ["France", "Germany", "Spain"], key='geo_sim')
        age_sim = st.slider("Age", 18, 92, 45, key='age_sim')
        credit_sim = st.slider("Credit Score", 300, 850, 600, key='credit_sim')
        tenure_sim = st.slider("Tenure", 0, 10, 3, key='tenure_sim')
        balance_sim = st.number_input("Balance ($)", 0.0, 300000.0, 120000.0, step=5000.0, key='bal_sim')
        salary_sim = st.number_input("Salary ($)", 0.0, 250000.0, 95000.0, step=5000.0, key='sal_sim')
    
    with col_b:
        st.markdown('<div class="section-title">Intervention Variables</div>', unsafe_allow_html=True)
        st.markdown("*Adjust these to simulate retention interventions*")
        
        num_prod_sim = st.slider("Number of Products", 1, 4, 2, key='prod_sim')
        is_active_sim = st.selectbox("Active Member Status", ["No", "Yes"], key='act_sim')
        has_card_sim = st.selectbox("Has Credit Card", ["No", "Yes"], key='card_sim')
        gender_sim = st.selectbox("Gender", ["Male", "Female"], key='gen_sim')
    
    # Compute probability for range of scenarios
    def make_pred(n_prod, is_act, n_prod2=None):
        if n_prod2 is None: n_prod2 = n_prod
        inp = {
            'CreditScore': credit_sim, 'Age': age_sim, 'Tenure': tenure_sim,
            'Balance': balance_sim, 'NumOfProducts': n_prod,
            'HasCrCard': 1 if has_card_sim == "Yes" else 0,
            'IsActiveMember': 1 if is_act == "Yes" else 0,
            'EstimatedSalary': salary_sim,
            'Geography_France': 1 if geo_sim=="France" else 0,
            'Geography_Germany': 1 if geo_sim=="Germany" else 0,
            'Geography_Spain': 1 if geo_sim=="Spain" else 0,
            'Gender_Female': 1 if gender_sim=="Female" else 0,
            'Gender_Male': 1 if gender_sim=="Male" else 0,
        }
        inp['Balance_Salary_Ratio'] = balance_sim / (salary_sim + 1)
        inp['Product_Density'] = n_prod / (tenure_sim + 1)
        inp['Engagement_Product'] = (1 if is_act=="Yes" else 0) * n_prod
        inp['Age_Tenure'] = age_sim * tenure_sim
        X_inp = pd.DataFrame([inp])[feature_cols]
        return trained['Gradient Boosting'][0].predict_proba(X_inp)[0][1] * 100
    
    # Current risk
    current_prob = make_pred(num_prod_sim, is_active_sim)
    
    # Scenario comparison: product range
    probs_products = [make_pred(p, is_active_sim) for p in range(1, 5)]
    probs_active_yes = [make_pred(num_prod_sim, "Yes")]
    probs_active_no  = [make_pred(num_prod_sim, "No")]
    
    st.markdown("---")
    
    c1, c2, c3 = st.columns(3)
    risk_color = "#22cc66" if current_prob < 30 else "#ffaa22" if current_prob < 60 else "#ff4444"
    
    c1.markdown(f"""<div class="metric-card">
        <div class="label">Current Profile Risk</div>
        <div class="value" style="color:{risk_color}">{current_prob:.1f}%</div>
        <div class="sub">Churn Probability</div>
    </div>""", unsafe_allow_html=True)
    
    active_yes_prob = make_pred(num_prod_sim, "Yes")
    delta = current_prob - active_yes_prob
    c2.markdown(f"""<div class="metric-card">
        <div class="label">If Made Active Member</div>
        <div class="value" style="color:#22cc66">{active_yes_prob:.1f}%</div>
        <div class="sub">{'↓' if delta > 0 else '→'} {abs(delta):.1f}pp reduction</div>
    </div>""", unsafe_allow_html=True)
    
    opt_prod_prob = min(probs_products)
    opt_prod = [1,2,3,4][probs_products.index(opt_prod_prob)]
    c3.markdown(f"""<div class="metric-card">
        <div class="label">Optimal Product Count</div>
        <div class="value" style="color:#7aa3ff">{opt_prod} products</div>
        <div class="sub">Risk: {opt_prod_prob:.1f}%</div>
    </div>""", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        fig = go.Figure()
        colors = ['#22cc66' if p == min(probs_products) else '#ff4444' if p == max(probs_products) else '#3366ff' for p in probs_products]
        fig.add_trace(go.Bar(x=[1,2,3,4], y=probs_products,
                             marker_color=colors,
                             text=[f'{p:.1f}%' for p in probs_products],
                             textposition='outside'))
        fig.update_layout(title='Churn Risk by Number of Products',
                          xaxis_title='Number of Products',
                          yaxis_title='Churn Probability (%)',
                          template='plotly_dark',
                          paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff', yaxis_range=[0,100])
        st.plotly_chart(fig, use_container_width=True)
    
    with col_g2:
        # Age sweep
        ages = list(range(18, 93, 5))
        probs_age = []
        for a in ages:
            inp = {
                'CreditScore': credit_sim, 'Age': a, 'Tenure': tenure_sim,
                'Balance': balance_sim, 'NumOfProducts': num_prod_sim,
                'HasCrCard': 1 if has_card_sim=="Yes" else 0,
                'IsActiveMember': 1 if is_active_sim=="Yes" else 0,
                'EstimatedSalary': salary_sim,
                'Geography_France': 1 if geo_sim=="France" else 0,
                'Geography_Germany': 1 if geo_sim=="Germany" else 0,
                'Geography_Spain': 1 if geo_sim=="Spain" else 0,
                'Gender_Female': 1 if gender_sim=="Female" else 0,
                'Gender_Male': 1 if gender_sim=="Male" else 0,
            }
            inp['Balance_Salary_Ratio'] = balance_sim / (salary_sim + 1)
            inp['Product_Density'] = num_prod_sim / (tenure_sim + 1)
            inp['Engagement_Product'] = (1 if is_active_sim=="Yes" else 0) * num_prod_sim
            inp['Age_Tenure'] = a * tenure_sim
            X_inp = pd.DataFrame([inp])[feature_cols]
            probs_age.append(trained['Gradient Boosting'][0].predict_proba(X_inp)[0][1]*100)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ages, y=probs_age, mode='lines+markers',
                                  line=dict(color='#3366ff', width=2),
                                  fill='tozeroy', fillcolor='rgba(51,102,255,0.15)'))
        fig.add_vline(x=age_sim, line_dash='dash', line_color='#ffaa33',
                      annotation_text=f'Current: {age_sim}y', annotation_font_color='#ffaa33')
        fig.update_layout(title='Churn Risk Across Age Range',
                          xaxis_title='Age', yaxis_title='Churn Probability (%)',
                          template='plotly_dark',
                          paper_bgcolor='#0d1b3e', plot_bgcolor='#0d1b3e',
                          title_font_color='#c0d4ff', yaxis_range=[0,100])
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""<div class="insight-box">
    💡 <strong>Simulator Tip:</strong> Use the intervention variables (right column) to test retention strategies. 
    Converting an inactive member to active typically reduces churn risk by 10–25 percentage points. 
    Reducing products from 3→2 can cut risk by up to 60 points for at-risk customers.
    </div>""", unsafe_allow_html=True)