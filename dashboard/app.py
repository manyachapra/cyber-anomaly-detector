import sys
import os
import json
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from src.predict import load_models, predict_single, predict_batch
except ImportError:
    st.error("Failed to import modules from src. Make sure the project structure is correct.")
    st.stop()

# Page Setup
st.set_page_config(page_title='Cyber Anomaly Detector', page_icon='🛡️', layout='wide')

# Custom CSS styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1E1E1E;
        border: 1px solid #333;
        border-radius: 5px;
        padding: 20px;
        text-align: center;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.3);
    }
    .metric-title {
        color: #A0A0A0;
        font-size: 14px;
        font-weight: bold;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .metric-value {
        color: #FFFFFF;
        font-size: 28px;
        font-weight: bold;
    }
    .badge-green {
        background-color: #2E7D32;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        font-weight: bold;
    }
    .badge-yellow {
        background-color: #F9A825;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        font-weight: bold;
    }
    .badge-red {
        background-color: #C62828;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '..')
DATA_PATH = os.path.join(PROJECT_ROOT, 'data/raw/access_logs.csv')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')

@st.cache_data
def load_data():
    """Load raw access logs data."""
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

@st.cache_resource
def get_models():
    """Load machine learning models."""
    try:
        return load_models(MODELS_DIR)
    except FileNotFoundError:
        return None

@st.cache_data
def get_predictions(_df, _models):
    """Run batch predictions and return dataframe with risk scores."""
    if _df.empty or _models is None:
        return pd.DataFrame()
    try:
        preds = predict_batch(_df, _models)
        # Assume preds is a list of dictionaries with risk_score and other details
        # Alternatively, it might be a DataFrame, let's adapt depending on predict_batch output
        if isinstance(preds, pd.DataFrame):
            return preds
        elif isinstance(preds, list):
            result_df = _df.copy()
            risk_scores = [p['risk_score'] for p in preds]
            result_df['risk_score'] = risk_scores
            if 'attack_type' not in result_df.columns:
                result_df['attack_type'] = [p.get('attack_type', 'Unknown') for p in preds]
            return result_df
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"Failed to generate predictions: {e}")
        return pd.DataFrame()

# Load Data and Models
raw_df = load_data()
models = get_models()

# Sidebar Navigation
st.sidebar.title("🛡️ Cyber Anomaly")
st.sidebar.markdown("Behavioral Anomaly Detection Dashboard")
st.sidebar.divider()
page = st.sidebar.radio("Navigation", ["📊 Overview", "⚠️ Risk Analysis", "🔍 Predict", "📋 History", "🧠 Model Insights"])

if models is None and page in ["⚠️ Risk Analysis", "🔍 Predict", "📋 History"]:
    st.warning("Models not found. Please train models first to use this feature.")
    
if raw_df.empty and page in ["📊 Overview", "⚠️ Risk Analysis", "📋 History"]:
    st.warning("Data not found. Please ensure data/raw/access_logs.csv exists.")

# PAGE 1: Overview
if page == "📊 Overview":
    st.title("System Overview")
    
    if not raw_df.empty:
        # Metrics
        total_logs = len(raw_df)
        anomalies = len(raw_df[raw_df['label'] == 1]) if 'label' in raw_df.columns else 0
        normal_logs = total_logs - anomalies
        anomaly_rate = (anomalies / total_logs * 100) if total_logs > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-title">Total Logs</div><div class="metric-value">{total_logs:,}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-title">Normal Logs</div><div class="metric-value">{normal_logs:,}</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-title">Anomalies</div><div class="metric-value">{anomalies:,}</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><div class="metric-title">Anomaly Rate %</div><div class="metric-value">{anomaly_rate:.2f}%</div></div>', unsafe_allow_html=True)
            
        st.write("---")
        
        # Charts
        col_charts_1, col_charts_2 = st.columns(2)
        
        with col_charts_1:
            st.subheader("Attack Type Distribution")
            if 'attack_type' in raw_df.columns:
                attack_counts = raw_df['attack_type'].value_counts().reset_index()
                attack_counts.columns = ['Attack Type', 'Count']
                fig_attack = px.bar(attack_counts, x='Attack Type', y='Count', 
                                    color='Attack Type', template='plotly_dark')
                st.plotly_chart(fig_attack, use_container_width=True)
            else:
                st.info("Attack type data not available.")
                
        with col_charts_2:
            st.subheader("Login Status")
            if 'login_status' in raw_df.columns:
                login_counts = raw_df['login_status'].value_counts().reset_index()
                login_counts.columns = ['Login Status', 'Count']
                fig_login = px.pie(login_counts, values='Count', names='Login Status', 
                                   hole=0.4, template='plotly_dark')
                st.plotly_chart(fig_login, use_container_width=True)
            else:
                st.info("Login status data not available.")
                
        st.write("---")
        st.subheader("Timeline of Events")
        
        # Timeline
        timeline_df = raw_df.copy()
        timeline_df['date'] = timeline_df['timestamp'].dt.date
        
        if 'label' in timeline_df.columns:
            timeline_grouped = timeline_df.groupby(['date', 'label']).size().reset_index(name='count')
            timeline_grouped['label'] = timeline_grouped['label'].map({0: 'Normal', 1: 'Anomaly'})
            
            fig_timeline = px.line(timeline_grouped, x='date', y='count', color='label',
                                   template='plotly_dark', labels={'date': 'Date', 'count': 'Number of Events'})
            st.plotly_chart(fig_timeline, use_container_width=True)
        else:
            timeline_grouped = timeline_df.groupby('date').size().reset_index(name='count')
            fig_timeline = px.line(timeline_grouped, x='date', y='count', template='plotly_dark',
                                   labels={'date': 'Date', 'count': 'Number of Events'})
            st.plotly_chart(fig_timeline, use_container_width=True)

# PAGE 2: Risk Analysis
elif page == "⚠️ Risk Analysis":
    st.title("Risk Analysis")
    
    if not raw_df.empty and models is not None:
        detection_threshold = st.sidebar.slider('Detection Threshold', 10.0, 90.0, 50.0, 1.0)
        st.sidebar.info("Adjust the threshold to determine what risk score is considered an anomaly. Higher values increase precision (fewer false positives).")
        
        with st.spinner("Calculating risk scores..."):
            pred_df = get_predictions(raw_df, models)
            
        if not pred_df.empty and 'risk_score' in pred_df.columns:
            anomalies_count = len(pred_df[pred_df['risk_score'] >= detection_threshold])
            normal_count = len(pred_df[pred_df['risk_score'] < detection_threshold])
            st.write(f"**Detected Anomalies:** {anomalies_count} | **Normal Events:** {normal_count} (based on threshold {detection_threshold})")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Risk Score Distribution")
                fig_hist = px.histogram(pred_df, x="risk_score", nbins=50, 
                                        template="plotly_dark", 
                                        color_discrete_sequence=["#EF553B"],
                                        labels={"risk_score": "Risk Score"})
                st.plotly_chart(fig_hist, use_container_width=True)
                
            with col2:
                st.subheader("Risk by Attack Type")
                if 'attack_type' in pred_df.columns:
                    fig_box = px.box(pred_df, x="attack_type", y="risk_score", 
                                     color="attack_type", template="plotly_dark",
                                     labels={"attack_type": "Attack Type", "risk_score": "Risk Score"})
                    st.plotly_chart(fig_box, use_container_width=True)
            
            st.write("---")
            st.subheader("Highest Risk Entries")
            
            top_risk = pred_df.nlargest(20, 'risk_score')
            cols_to_show = ['timestamp', 'user_id', 'risk_score']
            if 'attack_type' in top_risk.columns: cols_to_show.append('attack_type')
            if 'country' in top_risk.columns: cols_to_show.append('country')
            
            st.dataframe(top_risk[cols_to_show].style.background_gradient(subset=['risk_score'], cmap='Reds'), 
                         use_container_width=True)
            
# PAGE 3: Predict
elif page == "🔍 Predict":
    st.title("Single Event Prediction")
    st.write("Analyze a specific login attempt or sequence of actions.")
    
    if models is not None:
        with st.form("predict_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                user_id = st.text_input("User ID", value="usr_12345")
                ip_address = st.text_input("IP Address", value="192.168.1.10")
                country = st.selectbox("Country", ["USA", "UK", "Canada", "Germany", "France", "Japan", "China", "India", "Brazil", "Australia"])
                city = st.text_input("City", value="New York")
                resource = st.selectbox("Resource", ["email", "dashboard", "reports", "admin_panel", "database", "ssh_server"])
                
            with col2:
                login_status = st.selectbox("Login Status", ["Success", "Failed"])
                failed_attempts = st.number_input("Failed Attempts", min_value=0, max_value=50, value=0)
                device_type = st.selectbox("Device Type", ["laptop", "desktop", "mobile", "tablet"])
                browser = st.selectbox("Browser", ["Chrome", "Firefox", "Safari", "Edge", "Other"])
                os_type = st.selectbox("OS", ["Windows", "macOS", "Linux", "Android", "iOS"])
                
            with col3:
                session_duration = st.number_input("Session Duration (s)", min_value=0, value=120)
                hour_of_day = st.slider("Hour of Day", 0, 23, 14)
                new_device = st.checkbox("New Device", value=False)
                vpn_used = st.checkbox("VPN Used", value=False)
                command_sequence = st.text_input("Command Sequence (optional)", value="")
                
            submit = st.form_submit_button("Analyze Threat")
            
        if submit:
            log_dict = {
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "user_id": user_id,
                "device_id": "dev_" + user_id,
                "ip_address": ip_address,
                "country": country,
                "city": city,
                "resource": resource,
                "login_status": login_status,
                "failed_attempts": failed_attempts,
                "device_type": device_type,
                "browser": browser,
                "os": os_type,
                "session_duration": session_duration,
                "hour_of_day": hour_of_day,
                "day_of_week": datetime.now().weekday(),
                "command_sequence": command_sequence if command_sequence else "login,view,logout",
                "new_device": int(new_device),
                "vpn_used": int(vpn_used),
                "attack_type": "Unknown",
                "label": 0
            }
            
            with st.spinner("Analyzing..."):
                try:
                    result = predict_single(log_dict, models)
                    
                    st.write("---")
                    st.subheader("Analysis Results")
                    
                    res_col1, res_col2 = st.columns(2)
                    
                    risk_score = result.get('risk_score', 0)
                    is_anomaly = result.get('is_anomaly', False)
                    attack_type = result.get('attack_type', 'Unknown')
                    explanation = result.get('explanation', {})
                    reasons = explanation.get('reasons', []) if explanation else []
                    
                    with res_col1:
                        # Gauge Chart
                        color = "green" if risk_score < 30 else "yellow" if risk_score < 60 else "red"
                        
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = risk_score,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Risk Score", 'font': {'size': 24}},
                            gauge = {
                                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                'bar': {'color': "white"},
                                'bgcolor': "black",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, 30], 'color': '#2E7D32'},
                                    {'range': [30, 60], 'color': '#F9A825'},
                                    {'range': [60, 100], 'color': '#C62828'}],
                            }
                        ))
                        fig.update_layout(template="plotly_dark", height=300)
                        st.plotly_chart(fig, use_container_width=True)
                        
                    with res_col2:
                        st.write("### Verdict")
                        if is_anomaly:
                            st.markdown(f'<span class="badge-red">ALERT: ANOMALY DETECTED</span>', unsafe_allow_html=True)
                            st.write("")
                            st.write(f"**Predicted Attack Type:** {attack_type}")
                        else:
                            st.markdown(f'<span class="badge-green">NORMAL ACTIVITY</span>', unsafe_allow_html=True)
                            
                        confidence = min(100, abs(risk_score - 50) * 2)
                        confidence_color = "green" if confidence >= 80 else "yellow" if confidence >= 50 else "red"
                        st.markdown(f"**Confidence:** <span style='color:{confidence_color}'>{confidence:.1f}%</span>", unsafe_allow_html=True)
                        st.caption("High confidence means the risk score is far from the 50 threshold boundary.")

                        if reasons:
                            st.write("### Key Factors")
                            for reason in reasons:
                                st.write(f"- {reason}")
                                
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

# PAGE 4: History
elif page == "📋 History":
    st.title("Event History")
    
    if not raw_df.empty and models is not None:
        with st.spinner("Loading history..."):
            pred_df = get_predictions(raw_df, models)
            
        if not pred_df.empty:
            # Sidebar Filters
            st.sidebar.subheader("Filters")
            
            # Risk Filter
            min_risk, max_risk = st.sidebar.slider("Risk Score Range", 0.0, 100.0, (0.0, 100.0))
            
            # Attack Type Filter
            available_attacks = ["All"] + list(pred_df['attack_type'].unique()) if 'attack_type' in pred_df.columns else ["All"]
            selected_attack = st.sidebar.selectbox("Attack Type", available_attacks)
            
            # Date Filter
            min_date = pred_df['timestamp'].min().date()
            max_date = pred_df['timestamp'].max().date()
            date_range = st.sidebar.date_input("Date Range", [min_date, max_date])
            
            # Apply Filters
            filtered_df = pred_df[
                (pred_df['risk_score'] >= min_risk) & 
                (pred_df['risk_score'] <= max_risk)
            ]
            
            if selected_attack != "All":
                filtered_df = filtered_df[filtered_df['attack_type'] == selected_attack]
                
            if len(date_range) == 2:
                filtered_df = filtered_df[
                    (filtered_df['timestamp'].dt.date >= date_range[0]) &
                    (filtered_df['timestamp'].dt.date <= date_range[1])
                ]
                
            filtered_df['confidence'] = filtered_df['risk_score'].apply(lambda x: min(100, abs(x - 50) * 2))
                
            st.write(f"Showing {len(filtered_df)} events")
            
            # Display Table
            cols = ['timestamp', 'user_id', 'ip_address', 'resource', 'risk_score', 'confidence']
            if 'attack_type' in filtered_df.columns: cols.append('attack_type')
            
            available_cols = [c for c in cols if c in filtered_df.columns]
            
            st.dataframe(filtered_df[available_cols].sort_values('timestamp', ascending=False), use_container_width=True)
            
            # Download
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Filtered Data as CSV",
                data=csv,
                file_name='filtered_anomaly_history.csv',
                mime='text/csv',
            )

# PAGE 5: Model Insights
elif page == "🧠 Model Insights":
    st.title("Model Insights")
    st.write("Understand model performance and feature importance.")
    
    tab1, tab2, tab3 = st.tabs(["Metrics", "Feature Importance", "Visualizations"])
    
    with tab1:
        st.subheader("Performance Metrics")
        metrics_path = os.path.join(REPORTS_DIR, 'evaluation_metrics.json')
        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            # Handle nested structure from evaluate.py
            ae_metrics = metrics.get('autoencoder', {})
            clf_metrics = metrics.get('classifier', {})
            
            st.markdown("#### Anomaly Detector (LSTM Autoencoder)")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("ROC-AUC", f"{ae_metrics.get('roc_auc', 0):.4f}")
            col2.metric("Precision", f"{ae_metrics.get('precision', 0):.4f}")
            col3.metric("Recall", f"{ae_metrics.get('recall', 0):.4f}")
            col4.metric("F1 Score", f"{ae_metrics.get('f1_score', 0):.4f}")
            
            st.markdown("#### Attack Classifier (Random Forest)")
            col5, col6, col7, col8 = st.columns(4)
            col5.metric("Accuracy", f"{clf_metrics.get('accuracy', 0):.4f}")
            col6.metric("Precision (Macro)", f"{clf_metrics.get('precision_macro', 0):.4f}")
            col7.metric("Recall (Macro)", f"{clf_metrics.get('recall_macro', 0):.4f}")
            col8.metric("F1 (Macro)", f"{clf_metrics.get('f1_macro', 0):.4f}")
        except FileNotFoundError:
            st.info("Performance metrics file not found. Run the pipeline first (`python main.py`).")
        except Exception as e:
            st.warning(f"Error loading metrics: {e}")
            
    with tab2:
        st.subheader("SHAP Feature Importance")
        shap_path = os.path.join(REPORTS_DIR, 'shap_feature_importance.json')
        try:
            with open(shap_path, 'r') as f:
                shap_data = json.load(f)
            
            # shap_data is a list of {feature, importance} dicts from evaluate.py
            shap_df = pd.DataFrame(shap_data)
            shap_df = shap_df.sort_values(by='importance', ascending=False).head(15)
            shap_df = shap_df.sort_values(by='importance', ascending=True)  # Ascending for horizontal bar
            
            fig = px.bar(shap_df, x='importance', y='feature', orientation='h',
                         title='Top 15 Most Important Features',
                         template='plotly_dark')
            st.plotly_chart(fig, use_container_width=True)
            
            shap_summary_path = os.path.join(REPORTS_DIR, 'shap_summary.png')
            if os.path.exists(shap_summary_path):
                st.image(shap_summary_path, caption="SHAP Summary Plot")
            else:
                st.info("SHAP summary plot image not found.")
                
        except FileNotFoundError:
            st.info("SHAP feature importance data not found. Run model explainability first.")
            
    with tab3:
        st.subheader("Model Evaluation Visualizations")
        col1, col2 = st.columns(2)
        
        with col1:
            cm_path = os.path.join(REPORTS_DIR, 'confusion_matrix.png')
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix")
            else:
                st.info("Confusion matrix image not found.")
                
        with col2:
            roc_path = os.path.join(REPORTS_DIR, 'roc_curve.png')
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC Curve")
            else:
                st.info("ROC curve image not found.")
