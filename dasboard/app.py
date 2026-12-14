from dash import Dash, html, dcc, Input, Output, State, ctx
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. LOAD DATA & MODEL
import os
app_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(app_dir)
df = pd.read_csv(os.path.join(base_dir, 'train.csv'))

try:
    model = joblib.load(os.path.join(base_dir, 'model_pipeline.pkl'))
    scaler = None # Scaler is inside the pipeline now
except Exception as e:
    model = None
    scaler = None
    print(f"Error loading model pipeline: {e}")

# 2. APP SETUP
external_stylesheets = ['https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600&display=swap']
app = Dash(__name__, external_stylesheets=external_stylesheets, suppress_callback_exceptions=True)
app.title = "HR Analytics & Prediction"

COLORS = {
    'background': '#000000', # Onyx Black
    'card': '#0a0a0a', # Deep Dark Charcoal
    'text': '#ffffff', # Pure White
    'muted': '#8c8c8c', # Muted Grey
    'accent': '#ffffff', # White
    'success': '#2ecc71', # Clear Green for easy readability (Stayed)
    'danger': '#e74c3c', # Clear Red for easy readability (Left)
    'warning': '#f1c40f', # Clear Yellow
    'heatmap_colors': [[0.0, '#0a0a0a'], [1.0, '#ffffff']]
}

tab_style = {'backgroundColor': COLORS['card'], 'color': COLORS['muted'], 'border': 'none', 'padding': '15px', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}
tab_selected_style = {'backgroundColor': COLORS['background'], 'color': COLORS['accent'], 'border': 'none', 'borderTop': f"2px solid {COLORS['accent']}", 'padding': '15px', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}

def get_options(col):
    return [{'label': str(i), 'value': str(i)} for i in df[col].unique()] if col in df.columns else []

def get_default(col):
    return df[col].mode()[0] if col in df.columns else None

# Helper to create styled chart containers with descriptions
def chart_container(component, description, width='48%'):
    return html.Div([
        component,
        html.P(description, style={'color': COLORS['muted'], 'fontSize': '13px', 'padding': '0 20px 20px 20px', 'margin': '0', 'textAlign': 'left', 'lineHeight': '1.6', 'fontFamily': 'Montserrat, sans-serif'})
    ], style={'width': width, 'backgroundColor': COLORS['card'], 'borderRadius': '0px', 'border': f"1px solid #1a1a1a", 'marginBottom': '30px', 'overflow': 'hidden'})

# 3. LAYOUT
app.layout = html.Div([
    html.H1("Advanced HR Analytics & ML Prediction System", style={'textAlign': 'center', 'color': COLORS['accent'], 'padding': '30px 0', 'margin': '0', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'letterSpacing': '2px', 'textTransform': 'uppercase'}),
    
    # TABS
    html.Div([
        dcc.Tabs(id="tabs", value='tab-dashboard', children=[
            dcc.Tab(label='Dashboard', value='tab-dashboard', style=tab_style, selected_style=tab_selected_style),
            dcc.Tab(label='Advanced Analytics', value='tab-analytics', style=tab_style, selected_style=tab_selected_style),
            dcc.Tab(label='ML Prediction System', value='tab-predict', style=tab_style, selected_style=tab_selected_style),
            dcc.Tab(label='Model Evaluation', value='tab-eval', style=tab_style, selected_style=tab_selected_style),
        ], style={'margin': '0', 'padding': '0', 'border': 'none'})
    ], style={'marginBottom': '20px'}),
    
    # SHARED FILTERS
    html.Div(id='shared-filters', children=[
        html.Div([
            html.Div([html.Label("Gender", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif'}), dcc.Dropdown(id='gender-filter', options=get_options('Gender'), value=None, placeholder="All")], style={'width': '24%', 'color': 'black', 'fontFamily': 'Montserrat, sans-serif'}),
            html.Div([html.Label("Overtime", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif'}), dcc.Dropdown(id='overtime-filter', options=get_options('Overtime'), value=None, placeholder="All")], style={'width': '24%', 'color': 'black', 'fontFamily': 'Montserrat, sans-serif'}),
            html.Div([html.Label("Remote Work", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif'}), dcc.Dropdown(id='remote-filter', options=get_options('Remote Work'), value=None, placeholder="All")], style={'width': '24%', 'color': 'black', 'fontFamily': 'Montserrat, sans-serif'}),
            html.Div([html.Label("Job Satisfaction", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif'}), dcc.Dropdown(id='satisfaction-filter', options=[{'label': str(i), 'value': str(i)} for i in sorted(df['Job Satisfaction'].unique())] if 'Job Satisfaction' in df.columns else [], value=None, placeholder="All")], style={'width': '24%', 'color': 'black', 'fontFamily': 'Montserrat, sans-serif'}),
        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '20px', 'backgroundColor': COLORS['card'], 'padding': '20px', 'border': '1px solid #1a1a1a'}),
        html.Div([
            html.Button("Download Report (CSV)", id="btn-download", style={'backgroundColor': 'transparent', 'color': COLORS['accent'], 'padding': '10px 20px', 'border': f"1px solid {COLORS['accent']}", 'cursor': 'pointer', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
            dcc.Download(id="download-dataframe-csv")
        ], style={'marginBottom': '20px', 'textAlign': 'right'})
    ]),
    
    # TAB 1: DASHBOARD CONTENT
    html.Div(id='content-dashboard', children=[
        html.Div([
            html.Div([html.H3("Total Employees", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='kpi-total', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '23%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['accent']}"}),
            html.Div([html.H3("Attrition Rate", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='kpi-attrition', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '23%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['danger']}"}),
            html.Div([html.H3("Avg Salary", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='kpi-salary', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '23%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['success']}"}),
            html.Div([html.H3("Avg Tenure", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='kpi-tenure', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '23%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['warning']}"})
        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginTop': '20px'}),
        
        # ABOUT THE DATASET SECTION
        html.Div([
            html.H2("About the Dataset", style={'color': COLORS['accent'], 'marginBottom': '15px', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
            html.P("This dashboard leverages a comprehensive Human Resources dataset to analyze and predict employee attrition. The dataset includes demographic information (such as Age and Gender), employment details (such as Job Role, Monthly Income, and Company Tenure), and subjective metrics (such as Job Satisfaction and Work-Life Balance). The target variable, 'Attrition', indicates whether an employee has left the company or stayed. By analyzing these factors, we can uncover patterns that drive turnover.", style={'color': COLORS['muted'], 'lineHeight': '1.8', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif'}),
            
            html.H2("Application Features", style={'color': COLORS['accent'], 'marginTop': '40px', 'marginBottom': '15px', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
            html.P("• Dashboard: Provides a high-level overview of key performance indicators (KPIs) such as total headcount, attrition rate, and average salary.", style={'color': COLORS['muted'], 'lineHeight': '1.8', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif'}),
            html.P("• Advanced Analytics: Offers deep exploratory data analysis through interactive charts, highlighting correlations and trends between employee features and turnover.", style={'color': COLORS['muted'], 'lineHeight': '1.8', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif'}),
            html.P("• ML Prediction System: Allows you to input specific employee details into a machine learning model to predict their individual likelihood of leaving the company.", style={'color': COLORS['muted'], 'lineHeight': '1.8', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif'}),
            html.P("• Model Evaluation: Evaluates the predictive model's performance on the entire filtered dataset, providing accuracy metrics and risk distributions.", style={'color': COLORS['muted'], 'lineHeight': '1.8', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif'}),
        ], style={'backgroundColor': COLORS['card'], 'padding': '50px', 'border': '1px solid #1a1a1a', 'marginTop': '40px'})
    ]),
    
    # TAB 2: ANALYTICS CONTENT
    html.Div(id='content-analytics', children=[
        html.Div([
            chart_container(dcc.Graph(id='attrition-drivers-chart'), "Highlights the top features that strongly correlate with employees leaving the company."), 
            chart_container(dcc.Graph(id='retention-drivers-chart'), "Highlights the top features that strongly correlate with employees staying at the company.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='attrition-dist-chart'), "Shows the total count of employees who have left the company versus those who stayed."), 
            chart_container(dcc.Graph(id='remote-pie-chart'), "Displays the proportion of employees working remotely compared to those working on-site.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='income-dist-chart'), "Compares the distribution of monthly salaries between employees who stayed and those who left."), 
            chart_container(dcc.Graph(id='worklife-attrition-chart'), "Illustrates how different levels of work-life balance impact the likelihood of an employee leaving.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='overtime-attrition-chart'), "Shows the relationship between working overtime and employee turnover."), 
            chart_container(dcc.Graph(id='correlation-heatmap'), "Displays the statistical relationship between different numerical features. Values closer to 1 or -1 indicate a stronger relationship.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='satisfaction-attrition-chart'), "Breaks down attrition rates across different job satisfaction levels."), 
            chart_container(dcc.Graph(id='leadership-attrition-chart'), "Examines whether having leadership opportunities affects employee retention.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='recognition-attrition-chart'), "Shows how employee recognition correlates with their decision to stay or leave."), 
            chart_container(dcc.Graph(id='reputation-attrition-chart'), "Visualizes the impact of the company's reputation on employee attrition.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'})
    ]),
    
    # TAB 3: PREDICTION CONTENT
    html.Div(id='content-predict', children=[
        html.Div([
            html.Div([
                html.H2("Employee Details Form", style={'color': COLORS['accent'], 'marginBottom': '30px', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
                html.Div([
                    # Column 1
                    html.Div([
                        html.Label("Age", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-age', type='number', value=30, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Gender", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-gender', options=[{'label': 'Male', 'value': 'Male'}, {'label': 'Female', 'value': 'Female'}], value='Male', style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Marital Status", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-marital', options=get_options('Marital Status'), value=get_default('Marital Status'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Education Level", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-edu', options=get_options('Education Level'), value=get_default('Education Level'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Number of Dependents", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-dep', type='number', value=0, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Distance from Home", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-dist', type='number', value=10, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Monthly Income", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-income', type='number', value=5000, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'})
                    ]),
                    # Column 2
                    html.Div([
                        html.Label("Job Role", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-role', options=get_options('Job Role'), value=get_default('Job Role'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Job Level", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-level', options=get_options('Job Level'), value=get_default('Job Level'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Years at Company", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-years', type='number', value=5, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Company Tenure", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-tenure', type='number', value=5, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Company Size", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-size', options=get_options('Company Size'), value=get_default('Company Size'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Remote Work", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-remote', options=[{'label': 'Yes', 'value': 'Yes'}, {'label': 'No', 'value': 'No'}], value='No', style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Overtime", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-overtime', options=[{'label': 'Yes', 'value': 'Yes'}, {'label': 'No', 'value': 'No'}], value='No', style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'})
                    ]),
                    # Column 3
                    html.Div([
                        html.Label("Performance Rating", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-perf', options=get_options('Performance Rating'), value=get_default('Performance Rating'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Number of Promotions", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Input(id='pred-prom', type='number', value=0, style={'width': '100%', 'marginBottom': '20px', 'padding': '10px', 'backgroundColor': '#111', 'border': '1px solid #333', 'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Work-Life Balance (1-4)", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Slider(1, 4, 1, value=3, id='pred-wlb'), html.Div(style={'marginBottom': '20px'}),
                        html.Label("Job Satisfaction (1-4)", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Slider(1, 4, 1, value=3, id='pred-sat'), html.Div(style={'marginBottom': '20px'}),
                        html.Label("Employee Recognition", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-recog', options=get_options('Employee Recognition'), value=get_default('Employee Recognition'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Leadership Opportunities", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-lead', options=get_options('Leadership Opportunities'), value=get_default('Leadership Opportunities'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Innovation Opportunities", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-innov', options=get_options('Innovation Opportunities'), value=get_default('Innovation Opportunities'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'}),
                        html.Label("Company Reputation", style={'color': COLORS['muted'], 'fontFamily': 'Montserrat, sans-serif', 'fontSize': '12px', 'textTransform': 'uppercase'}), dcc.Dropdown(id='pred-rep', options=get_options('Company Reputation'), value=get_default('Company Reputation'), style={'color': 'black', 'marginBottom': '20px', 'fontFamily': 'Montserrat, sans-serif'})
                    ])
                ], style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr 1fr', 'gap': '30px'}),
                html.Button('Predict Attrition Probability', id='btn-predict', style={'backgroundColor': COLORS['accent'], 'color': '#000', 'padding': '15px', 'width': '100%', 'border': 'none', 'cursor': 'pointer', 'fontWeight': '600', 'marginTop': '30px', 'fontSize': '14px', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'})
            ], style={'width': '45%', 'backgroundColor': COLORS['card'], 'padding': '50px', 'border': '1px solid #1a1a1a'}),
            html.Div([
                html.H2("Retention Probability", style={'color': COLORS['accent'], 'textAlign': 'center', 'fontWeight': '500', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
                dcc.Graph(id='gauge-chart'),
                html.H3(id='prediction-result', style={'color': COLORS['text'], 'textAlign': 'center', 'marginTop': '20px', 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
                html.Div([
                    html.Button("Download Prediction Report", id="btn-download-pred", style={'backgroundColor': 'transparent', 'color': COLORS['accent'], 'padding': '15px', 'border': f"1px solid {COLORS['accent']}", 'cursor': 'pointer', 'marginTop': '30px', 'width': '80%', 'fontWeight': '400', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}),
                    dcc.Download(id="download-pred-csv")
                ], style={'display': 'flex', 'justifyContent': 'center'})
            ], style={'width': '50%', 'backgroundColor': COLORS['card'], 'padding': '50px', 'border': '1px solid #1a1a1a', 'display': 'flex', 'flexDirection': 'column', 'justifyContent': 'center'})
        ], style={'display': 'flex', 'justifyContent': 'space-between'})
    ]),
    
    # TAB 4: MODEL EVALUATION CONTENT
    html.Div(id='content-eval', children=[
        html.Div([
            html.Div([html.H3("Global Accuracy", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='eval-accuracy', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '48%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['success']}"}),
            html.Div([html.H3("Total Evaluated", style={'color': COLORS['muted'], 'fontWeight': '300', 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'fontSize': '12px', 'letterSpacing': '1px'}), html.H2(id='eval-total', style={'color': COLORS['text'], 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500', 'letterSpacing': '1px'})], style={'background': COLORS['card'], 'padding': '30px', 'border': '1px solid #1a1a1a', 'width': '48%', 'textAlign': 'center', 'borderBottom': f"2px solid {COLORS['accent']}"})
        ], style={'display': 'flex', 'justifyContent': 'space-between', 'marginTop': '20px', 'marginBottom': '40px'}),
        
        html.Div([
            chart_container(dcc.Graph(id='eval-confusion-matrix'), "Evaluates the machine learning model by comparing its predicted stay/leave outcomes against the actual historical data."), 
            chart_container(dcc.Graph(id='eval-risk-distribution'), "Categorizes all currently filtered employees into Low, Medium, and High risk buckets based on the model's predictions.")
        ], style={'display': 'flex', 'justifyContent': 'space-between'}),
        html.Div([
            chart_container(dcc.Graph(id='eval-retention-trend'), "Maps the average predicted retention probability against employee tenure, highlighting at what year employees are most likely to leave.", width='100%')
        ], style={'display': 'flex', 'justifyContent': 'space-between'})
    ])
    
], style={'backgroundColor': COLORS['background'], 'minHeight': '100vh', 'fontFamily': 'Inter, sans-serif', 'padding': '30px'})


# 4. CALLBACKS

@app.callback(
    [Output('content-dashboard', 'style'), Output('content-analytics', 'style'), Output('content-predict', 'style'), Output('content-eval', 'style'), Output('shared-filters', 'style')],
    [Input('tabs', 'value')]
)
def render_tab_content(tab):
    d = {'display': 'block'} if tab == 'tab-dashboard' else {'display': 'none'}
    a = {'display': 'block'} if tab == 'tab-analytics' else {'display': 'none'}
    p = {'display': 'block'} if tab == 'tab-predict' else {'display': 'none'}
    e = {'display': 'block'} if tab == 'tab-eval' else {'display': 'none'}
    f = {'display': 'block'} if tab in ['tab-dashboard', 'tab-analytics', 'tab-eval'] else {'display': 'none'}
    return d, a, p, e, f

@app.callback(
    Output("download-dataframe-csv", "data"),
    Input("btn-download", "n_clicks"),
    [State('gender-filter', 'value'), State('overtime-filter', 'value'), State('remote-filter', 'value'), State('satisfaction-filter', 'value')], prevent_initial_call=True
)
def download_data(n_clicks, gender, overtime, remote, satisfaction):
    filtered_df = df.copy()
    if gender: filtered_df = filtered_df[filtered_df['Gender'] == gender]
    if overtime: filtered_df = filtered_df[filtered_df['Overtime'] == overtime]
    if remote: filtered_df = filtered_df[filtered_df['Remote Work'] == remote]
    if satisfaction: filtered_df = filtered_df[filtered_df['Job Satisfaction'] == int(satisfaction)]
    return dcc.send_data_frame(filtered_df.to_csv, "hr_analytics_report.csv")

def style_fig(fig):
    return fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font={'color': COLORS['muted'], 'family': 'Montserrat, sans-serif'}, margin=dict(l=20, r=20, t=60, b=20), title_font={'family': 'Montserrat, sans-serif', 'color': COLORS['text'], 'size': 16, 'color': COLORS['text']})

@app.callback(
    [Output('kpi-total', 'children'), Output('kpi-attrition', 'children'), Output('kpi-salary', 'children'), Output('kpi-tenure', 'children'),
     Output('attrition-dist-chart', 'figure'), Output('remote-pie-chart', 'figure'), Output('income-dist-chart', 'figure'), Output('worklife-attrition-chart', 'figure'),
     Output('attrition-drivers-chart', 'figure'), Output('retention-drivers-chart', 'figure'),
     Output('overtime-attrition-chart', 'figure'), Output('correlation-heatmap', 'figure'), Output('satisfaction-attrition-chart', 'figure'),
     Output('leadership-attrition-chart', 'figure'), Output('recognition-attrition-chart', 'figure'), Output('reputation-attrition-chart', 'figure')],
    [Input('gender-filter', 'value'), Input('overtime-filter', 'value'), Input('remote-filter', 'value'), Input('satisfaction-filter', 'value')]
)
def update_analytics(gender, overtime, remote, satisfaction):
    empty_fig = style_fig(go.Figure().update_layout(template='plotly_dark'))
    default_return = (0, "0%", "$0", "0 Yrs", empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, empty_fig)
    
    try:
        filtered_df = df.copy()
        if gender: filtered_df = filtered_df[filtered_df['Gender'] == gender]
        if overtime: filtered_df = filtered_df[filtered_df['Overtime'] == overtime]
        if remote: filtered_df = filtered_df[filtered_df['Remote Work'] == remote]
        if satisfaction: 
            try:
                filtered_df = filtered_df[filtered_df['Job Satisfaction'] == int(satisfaction)]
            except (ValueError, TypeError):
                pass
            
        total_emp = filtered_df.shape[0]
        
        if total_emp == 0 or filtered_df.empty:
            return default_return
            
        avg_sal_raw = filtered_df['Monthly Income'].mean() if 'Monthly Income' in filtered_df.columns else 0
        avg_sal = 0 if pd.isna(avg_sal_raw) else round(avg_sal_raw, 2)
        
        avg_ten_raw = filtered_df['Company Tenure'].mean() if 'Company Tenure' in filtered_df.columns else 0
        avg_ten = 0 if pd.isna(avg_ten_raw) else round(avg_ten_raw, 2)
        
        if 'Attrition' in filtered_df.columns and total_emp > 0:
            attr_rate = round((filtered_df['Attrition'] == 'Left').mean() * 100, 2)
        else:
            attr_rate = 0
        
        cmap = {'Left': COLORS['danger'], 'Stayed': COLORS['success']}
        
        f_attr = style_fig(px.histogram(filtered_df, x='Attrition', color='Attrition', template='plotly_dark', title='Attrition Distribution', color_discrete_map=cmap)) if 'Attrition' in filtered_df.columns else empty_fig
        f_pie = style_fig(px.pie(filtered_df, names='Remote Work', template='plotly_dark', title='Remote Work Distribution', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)) if 'Remote Work' in filtered_df.columns else empty_fig
        f_inc = style_fig(px.box(filtered_df, x='Attrition', y='Monthly Income', color='Attrition', template='plotly_dark', title='Salary Distribution by Attrition', color_discrete_map=cmap)) if 'Monthly Income' in filtered_df.columns else empty_fig
        f_wlb = style_fig(px.histogram(filtered_df, x='Work-Life Balance', color='Attrition', barmode='group', template='plotly_dark', title='Work-Life Balance vs Attrition', color_discrete_map=cmap)) if 'Work-Life Balance' in filtered_df.columns else empty_fig
        
        f_over = style_fig(px.histogram(filtered_df, x='Overtime', color='Attrition', barmode='group', template='plotly_dark', title='Overtime vs Attrition', color_discrete_map=cmap)) if 'Overtime' in filtered_df.columns else empty_fig
        f_sat = style_fig(px.histogram(filtered_df, x='Job Satisfaction', color='Attrition', barmode='group', template='plotly_dark', title='Job Satisfaction vs Attrition', color_discrete_map=cmap)) if 'Job Satisfaction' in filtered_df.columns else empty_fig
        f_lead = style_fig(px.histogram(filtered_df, x='Leadership Opportunities', color='Attrition', barmode='group', template='plotly_dark', title='Leadership Opportunities vs Attrition', color_discrete_map=cmap)) if 'Leadership Opportunities' in filtered_df.columns else empty_fig
        f_rec = style_fig(px.histogram(filtered_df, x='Employee Recognition', color='Attrition', barmode='group', template='plotly_dark', title='Employee Recognition vs Attrition', color_discrete_map=cmap)) if 'Employee Recognition' in filtered_df.columns else empty_fig
        f_rep = style_fig(px.histogram(filtered_df, x='Company Reputation', color='Attrition', barmode='group', template='plotly_dark', title='Company Reputation vs Attrition', color_discrete_map=cmap)) if 'Company Reputation' in filtered_df.columns else empty_fig
        
        f_imp_attr = empty_fig
        f_imp_ret = empty_fig
        f_heat = empty_fig

        if 'Attrition' in filtered_df.columns and len(filtered_df['Attrition'].unique()) > 1:
            corr_df = filtered_df.copy()
            corr_df['Attrition_Num'] = (corr_df['Attrition'] == 'Left').astype(int)
            for col in corr_df.select_dtypes(include=['object']).columns:
                if col != 'Attrition': corr_df[col] = corr_df[col].astype('category').cat.codes
                    
            numeric_cols = corr_df.select_dtypes(include=['int64', 'float64', 'int8', 'int32']).columns
            if 'Attrition_Num' in numeric_cols:
                correlations = corr_df[numeric_cols].corr()['Attrition_Num'].drop('Attrition_Num', errors='ignore').dropna()
                
                if not correlations.empty:
                    top_attrition = correlations[correlations > 0].sort_values(ascending=False).head(5)
                    top_retention = correlations[correlations < 0].sort_values(ascending=True).head(5)
                    
                    if not top_attrition.empty:
                        f_imp_attr = style_fig(px.bar(x=top_attrition.values, y=top_attrition.index, orientation='h', title='Top Attrition Drivers', template='plotly_dark', color_discrete_sequence=[COLORS['danger']]).update_layout(yaxis={'categoryorder':'total ascending'}, xaxis_title="Correlation", yaxis_title="Feature"))
                    if not top_retention.empty:
                        f_imp_ret = style_fig(px.bar(x=top_retention.values, y=top_retention.index, orientation='h', title='Top Retention Drivers', template='plotly_dark', color_discrete_sequence=[COLORS['success']]).update_layout(yaxis={'categoryorder':'total descending'}, xaxis_title="Correlation (Negative)", yaxis_title="Feature"))
            
            if len(numeric_cols) > 1:
                corr_matrix = corr_df[numeric_cols].corr()
                f_heat = style_fig(px.imshow(corr_matrix, text_auto=False, template='plotly_dark', title='Feature Correlation Heatmap', color_continuous_scale=COLORS['heatmap_colors']))
            
        return total_emp, f"{attr_rate}%", f"${avg_sal:,.0f}", f"{avg_ten} Yrs", f_attr, f_pie, f_inc, f_wlb, f_imp_attr, f_imp_ret, f_over, f_heat, f_sat, f_lead, f_rec, f_rep
    except Exception as e:
        print(f"Error in update_analytics: {e}")
        return default_return


# EVALUATION CALLBACK
@app.callback(
    [Output('eval-accuracy', 'children'), Output('eval-total', 'children'), Output('eval-confusion-matrix', 'figure'), Output('eval-risk-distribution', 'figure'), Output('eval-retention-trend', 'figure')],
    [Input('gender-filter', 'value'), Input('overtime-filter', 'value'), Input('remote-filter', 'value'), Input('satisfaction-filter', 'value')]
)
def update_evaluation(gender, overtime, remote, satisfaction):
    empty_fig = style_fig(go.Figure().update_layout(template='plotly_dark'))
    default_return = ("N/A", "0", empty_fig, empty_fig, empty_fig)
    
    try:
        filtered_df = df.copy()
        if gender: filtered_df = filtered_df[filtered_df['Gender'] == gender]
        if overtime: filtered_df = filtered_df[filtered_df['Overtime'] == overtime]
        if remote: filtered_df = filtered_df[filtered_df['Remote Work'] == remote]
        if satisfaction: 
            try:
                filtered_df = filtered_df[filtered_df['Job Satisfaction'] == int(satisfaction)]
            except (ValueError, TypeError):
                pass
        
        if filtered_df.empty or not model or 'Attrition' not in filtered_df.columns:
            return default_return
            
        X_eval = filtered_df.drop('Attrition', axis=1, errors='ignore')
        X_eval = X_eval.drop('Employee ID', axis=1, errors='ignore') # Ensure Employee ID is dropped if not used
        
        probs = model.predict_proba(X_eval)
        preds = model.predict(X_eval) 
        
        prob_leave = probs[:, 0]
        prob_stay = probs[:, 1]
        
        y_true = filtered_df['Attrition'] == 'Stayed'
        acc = accuracy_score(y_true, preds)
        
        # Check if enough unique classes exist for confusion matrix
        if len(y_true.unique()) > 0 and len(np.unique(preds)) > 0:
            cm = confusion_matrix(y_true, preds, labels=[False, True])
            z = [[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]]
            x = ['Predicted Leave', 'Predicted Stay']
            y = ['Actual Leave', 'Actual Stay']
            f_cm = style_fig(go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale=COLORS['heatmap_colors'], text=z, texttemplate="%{text}", hoverinfo="skip")).update_layout(title='Confusion Matrix', template='plotly_dark'))
        else:
            f_cm = empty_fig
            
        risks = []
        for p in prob_leave:
            if p >= 0.70: risks.append('High Risk')
            elif p >= 0.40: risks.append('Medium Risk')
            else: risks.append('Low Risk')
        risk_df = pd.DataFrame({'Risk Level': risks})
        f_risk = style_fig(px.histogram(risk_df, x='Risk Level', category_orders={'Risk Level': ['Low Risk', 'Medium Risk', 'High Risk']}, color='Risk Level', color_discrete_map={'Low Risk': COLORS['success'], 'Medium Risk': COLORS['warning'], 'High Risk': COLORS['danger']}, title='Employee Risk Distribution', template='plotly_dark'))
        
        if 'Company Tenure' in filtered_df.columns:
            trend_df = pd.DataFrame({'Company Tenure': filtered_df['Company Tenure'], 'Retention Probability': prob_stay})
            trend_agg = trend_df.groupby('Company Tenure').mean().reset_index()
            f_trend = style_fig(px.line(trend_agg, x='Company Tenure', y='Retention Probability', title='Average Retention Probability Trend by Tenure', template='plotly_dark', markers=True).update_traces(line_color=COLORS['accent']))
        else:
            f_trend = empty_fig
            
        return f"{acc*100:.1f}%", str(len(filtered_df)), f_cm, f_risk, f_trend
    except Exception as e:
        print(f"Error in update_evaluation: {e}")
        return default_return


# PREDICTION CALLBACK
@app.callback(
    [Output('gauge-chart', 'figure'), Output('prediction-result', 'children')],
    Input('btn-predict', 'n_clicks'),
    [State('pred-age', 'value'), State('pred-gender', 'value'), State('pred-marital', 'value'), State('pred-edu', 'value'), State('pred-dep', 'value'), State('pred-dist', 'value'), State('pred-income', 'value'),
     State('pred-role', 'value'), State('pred-level', 'value'), State('pred-years', 'value'), State('pred-tenure', 'value'), State('pred-size', 'value'), State('pred-remote', 'value'), State('pred-overtime', 'value'),
     State('pred-perf', 'value'), State('pred-prom', 'value'), State('pred-wlb', 'value'), State('pred-sat', 'value'), State('pred-recog', 'value'), State('pred-lead', 'value'), State('pred-innov', 'value'), State('pred-rep', 'value')]
)
def predict_attrition(n_clicks, age, gender, marital, edu, dep, dist, income, role, level, years, tenure, size, remote, overtime, perf, prom, wlb, sat, recog, lead, innov, rep):
    if not model:
        prob = 0.85
        pred_text = html.Div([html.H3("Prediction Result: Likely to STAY (Mock)", style={'color': COLORS['success'], 'fontFamily': 'Montserrat, sans-serif', 'textTransform': 'uppercase', 'letterSpacing': '1px'}), html.H4("Employee Risk Level: Low Risk", style={'color': COLORS['success'], 'marginTop': '10px'}), html.P("Confidence Score: 85.0%", style={'margin': '5px 0'}), html.P("Retention Probability: 85.0%", style={'margin': '5px 0'}), html.P("Attrition Probability: 15.0%", style={'margin': '5px 0'})])
    else:
        try:
            input_data = df.iloc[[0]].copy()
            if 'Attrition' in input_data.columns: input_data = input_data.drop('Attrition', axis=1)
            
            input_data['Age'] = age
            input_data['Gender'] = gender
            input_data['Marital Status'] = marital
            input_data['Education Level'] = edu
            input_data['Number of Dependents'] = dep
            input_data['Distance from Home'] = dist
            input_data['Monthly Income'] = income
            input_data['Job Role'] = role
            input_data['Job Level'] = level
            input_data['Years at Company'] = years
            input_data['Company Tenure'] = tenure
            input_data['Company Size'] = size
            input_data['Remote Work'] = remote
            input_data['Overtime'] = overtime
            input_data['Performance Rating'] = perf
            input_data['Number of Promotions'] = prom
            
            wlb_map = {1: 'Poor', 2: 'Fair', 3: 'Good', 4: 'Excellent'}
            sat_map = {1: 'Low', 2: 'Medium', 3: 'High', 4: 'Very High'}
            
            input_data['Work-Life Balance'] = wlb_map.get(wlb, 'Good')
            input_data['Job Satisfaction'] = sat_map.get(sat, 'High')
            
            input_data['Employee Recognition'] = recog
            input_data['Leadership Opportunities'] = lead
            input_data['Innovation Opportunities'] = innov
            input_data['Company Reputation'] = rep
            
            prob_arr = model.predict_proba(input_data)
            prob_leave = prob_arr[0][0]
            prob_stay = prob_arr[0][1] 
            
            status = "STAY" if prob_stay >= 0.5 else "LEAVE"
            confidence = prob_stay * 100 if prob_stay >= 0.5 else prob_leave * 100
                
            if prob_leave >= 0.70: risk_level, risk_color = "High Risk", '#dc3545'
            elif prob_leave >= 0.40: risk_level, risk_color = "Medium Risk", '#ffc107'
            else: risk_level, risk_color = "Low Risk", '#28a745'
                
            pred_text = html.Div([
                html.H3(f"Prediction Result: Likely to {status}", style={'color': '#28a745' if status == 'STAY' else '#dc3545', 'fontFamily': 'Montserrat, sans-serif'}),
                html.H4(f"Employee Risk Level: {risk_level}", style={'color': risk_color, 'marginTop': '10px', 'fontFamily': 'Montserrat, sans-serif', 'fontWeight': '500'}),
                html.P(f"Confidence Score: {confidence:.1f}%", style={'margin': '5px 0', 'fontFamily': 'Montserrat, sans-serif'}),
                html.P(f"Retention Probability: {prob_stay*100:.1f}%", style={'margin': '5px 0', 'fontFamily': 'Montserrat, sans-serif'}),
                html.P(f"Attrition Probability: {prob_leave*100:.1f}%", style={'margin': '5px 0', 'fontFamily': 'Montserrat, sans-serif'})
            ])
            prob = prob_stay
                
        except Exception as e:
            print("Prediction error:", e)
            prob = 0.5 
            pred_text = html.Div([html.H3("Status: Error making prediction", style={'fontFamily': 'Montserrat, sans-serif'})])
            
    fig = style_fig(go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, title={'text': "Retention Probability (%)", 'font': {'color': COLORS['text'], 'family': 'Montserrat, sans-serif'}},
        gauge={'axis': {'range': [None, 100], 'tickcolor': COLORS['muted']}, 'bar': {'color': COLORS['accent']}, 'steps': [{'range': [0, 40], 'color': '#dc3545'}, {'range': [40, 70], 'color': '#ffc107'}, {'range': [70, 100], 'color': '#28a745'}]}
    )))
    return fig, pred_text

# PREDICTION REPORT DOWNLOAD CALLBACK
@app.callback(
    Output("download-pred-csv", "data"),
    Input("btn-download-pred", "n_clicks"),
    [State('pred-age', 'value'), State('pred-gender', 'value'), State('pred-marital', 'value'), State('pred-edu', 'value'), State('pred-dep', 'value'), State('pred-dist', 'value'), State('pred-income', 'value'),
     State('pred-role', 'value'), State('pred-level', 'value'), State('pred-years', 'value'), State('pred-tenure', 'value'), State('pred-size', 'value'), State('pred-remote', 'value'), State('pred-overtime', 'value'),
     State('pred-perf', 'value'), State('pred-prom', 'value'), State('pred-wlb', 'value'), State('pred-sat', 'value'), State('pred-recog', 'value'), State('pred-lead', 'value'), State('pred-innov', 'value'), State('pred-rep', 'value')],
    prevent_initial_call=True
)
def download_prediction(n_clicks, age, gender, marital, edu, dep, dist, income, role, level, years, tenure, size, remote, overtime, perf, prom, wlb, sat, recog, lead, innov, rep):
    prob_leave = 0.0; prob_stay = 1.0; risk_level = "Unknown"
    if model:
        try:
            input_data = df.iloc[[0]].copy()
            if 'Attrition' in input_data.columns: input_data = input_data.drop('Attrition', axis=1)
            
            input_data['Age'] = age; input_data['Gender'] = gender; input_data['Marital Status'] = marital; input_data['Education Level'] = edu; input_data['Number of Dependents'] = dep; input_data['Distance from Home'] = dist; input_data['Monthly Income'] = income
            input_data['Job Role'] = role; input_data['Job Level'] = level; input_data['Years at Company'] = years; input_data['Company Tenure'] = tenure; input_data['Company Size'] = size; input_data['Remote Work'] = remote; input_data['Overtime'] = overtime
            wlb_map = {1: 'Poor', 2: 'Fair', 3: 'Good', 4: 'Excellent'}
            sat_map = {1: 'Low', 2: 'Medium', 3: 'High', 4: 'Very High'}
            
            input_data['Performance Rating'] = perf; input_data['Number of Promotions'] = prom; input_data['Work-Life Balance'] = wlb_map.get(wlb, 'Good'); input_data['Job Satisfaction'] = sat_map.get(sat, 'High'); input_data['Employee Recognition'] = recog; input_data['Leadership Opportunities'] = lead
            input_data['Innovation Opportunities'] = innov; input_data['Company Reputation'] = rep
            
            prob_arr = model.predict_proba(input_data)
            prob_leave, prob_stay = prob_arr[0][0], prob_arr[0][1]
            if prob_leave >= 0.70: risk_level = "High Risk"
            elif prob_leave >= 0.40: risk_level = "Medium Risk"
            else: risk_level = "Low Risk"
        except: pass
            
    report_data = {
        'Age': [age], 'Gender': [gender], 'Marital Status': [marital], 'Education Level': [edu], 'Number of Dependents': [dep], 'Distance from Home': [dist], 'Monthly Income': [income],
        'Job Role': [role], 'Job Level': [level], 'Years at Company': [years], 'Company Tenure': [tenure], 'Company Size': [size], 'Remote Work': [remote], 'Overtime': [overtime],
        'Performance Rating': [perf], 'Number of Promotions': [prom], 'Work-Life Balance': [wlb], 'Job Satisfaction': [sat], 'Employee Recognition': [recog], 'Leadership Opportunities': [lead],
        'Innovation Opportunities': [innov], 'Company Reputation': [rep], 'Retention Probability': [f"{prob_stay*100:.1f}%"], 'Attrition Probability': [f"{prob_leave*100:.1f}%"], 'Employee Risk Level': [risk_level]
    }
    return dcc.send_data_frame(pd.DataFrame(report_data).to_csv, "employee_prediction_report.csv", index=False)

if __name__ == '__main__':
    app.run(debug=True)