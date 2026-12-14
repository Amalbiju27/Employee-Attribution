import os
import pandas as pd
import joblib
import streamlit as st

COLORS = {
    'background': '#F3F4F6', # Light Gray
    'card': '#FFFFFF', # White
    'text': '#111827', # Text Dark
    'muted': '#6B7280', # Muted Gray for secondary text
    'accent': '#2563EB', # Accent Blue
    'navy': '#1E3A8A', # Navy
    'success': '#10B981', # Professional Green
    'danger': '#EF4444', # Professional Red
    'warning': '#F59E0B', # Professional Amber
    'heatmap_colors': [[0.0, '#FFFFFF'], [1.0, '#1E3A8A']]
}

@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'train.csv')
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return pd.DataFrame()

@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model_pipeline.pkl')
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Error loading model pipeline: {e}")
        return None

def style_fig(fig):
    """Applies global styling to Plotly figures to match the minimal white theme."""
    fig.update_layout(
        plot_bgcolor=COLORS['card'], 
        paper_bgcolor=COLORS['card'], 
        font={'color': COLORS['text'], 'family': 'Montserrat, sans-serif'}, 
        margin=dict(l=20, r=20, t=60, b=20), 
        title_font={'family': 'Montserrat, sans-serif', 'color': COLORS['navy'], 'size': 16}
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#E5E7EB', zerolinecolor='#E5E7EB')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#E5E7EB', zerolinecolor='#E5E7EB')
    return fig

def filter_dataframe(df, gender, overtime, remote, satisfaction):
    filtered_df = df.copy()
    if gender and gender != 'All': 
        filtered_df = filtered_df[filtered_df['Gender'] == gender]
    if overtime and overtime != 'All': 
        filtered_df = filtered_df[filtered_df['Overtime'] == overtime]
    if remote and remote != 'All': 
        filtered_df = filtered_df[filtered_df['Remote Work'] == remote]
    if satisfaction and satisfaction != 'All': 
        try:
            filtered_df = filtered_df[filtered_df['Job Satisfaction'] == int(satisfaction)]
        except (ValueError, TypeError):
            pass
    return filtered_df
