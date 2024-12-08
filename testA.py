import os
from threading import Timer
import webbrowser
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px
from dash import Dash, html, dcc, dependencies

# Load dataset
data_origin = 'Carbon_(CO2)_Emissions_by_Country.csv'
data_file = 'data_CO2_GAP.csv'
df_origin = pd.read_csv(data_origin)
df = pd.read_csv(data_file)

# Preprocessing: Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# PCA Analysis
features = ['population', 'life_exp', 'gdp_cap', 'Kilotons of Co2', 'Metric Tons Per Capita']
X = df[features]
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X)
df['PCA1'] = pca_result[:, 0]
df['PCA2'] = pca_result[:, 1]

# data original date by years
df_origin['Date'] = pd.to_datetime(df_origin['Date']).dt.year
df_total_kCo2_Years = df_origin.groupby(['Date'])['Kilotons of Co2'].sum().reset_index()

# KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Dash Application
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Analyse Exploratoire : Émissions de CO2 et Développement", style={'textAlign': 'center'}),

    # PCA Scatter Plot
    dcc.Graph(
        id='pca-scatter',
        figure=px.scatter(
            df, x='PCA1', y='PCA2', color='Cluster', hover_name='country',
            title='Projection PCA avec Clustering'
        )
    ),

    # GDP vs Emissions Scatter Plot
    dcc.Graph(
        id='gdp-emissions',
        figure=px.scatter(
            df, x='gdp_cap', y='Kilotons of Co2', size='population',
            color='Cluster', hover_name='country',
            log_x=True, title="PIB par habitant vs Émissions de CO2"
        )
    ),

    # Graphique des émissions de CO2 par pays et par année
    dcc.Graph(
        id='emissions-over-time',
        figure=px.line(
            df_total_kCo2_Years.sort_values(by='Date'), 
            x='Date', 
            y='Kilotons of Co2',
            title="Émissions de CO2 par pays au fil du temps"
        )
    )
])


def open_browser():
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open_new('http://127.0.0.1:1222/')

if __name__ == '__main__':
    Timer(1, open_browser).start()
    app.run_server(debug=True, port=1222)