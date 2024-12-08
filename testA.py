import os
from threading import Timer
import webbrowser
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px
from dash import Dash, html, dcc, dependencies
from geopy.geocoders import Nominatim
import plotly.graph_objects as go

# Charger le dataset combiné
data_file = 'data_CO2_GAP.csv'  # Changez par le chemin de votre fichier
df = pd.read_csv(data_file)

# charger le dataset original
data_origin = 'Carbon_(CO2)_Emissions_by_Country.csv'
df_origin = pd.read_csv(data_origin)

# Charger les coordonnées des pays
coordinates_file = 'country_coordinates.csv'
df_coords = pd.read_csv(coordinates_file)

# Extract unique years for dropdown selection
years = sorted(df_origin['Date'].unique())

# data original date by years
df_origin['Date'] = pd.to_datetime(df_origin['Date']).dt.year
df_total_kCo2_Years = df_origin.groupby(['Date','Region'])['Kilotons of Co2'].sum().reset_index()
df_total_metric_tons_Years = df_origin.groupby(['Date','Region'])['Metric Tons Per Capita'].sum().reset_index()

# Merge the datasets on the country column
df_map = df_origin.merge(df_coords, on='Country', how='left')

# Préparation des données
features = ['population', 'life_exp', 'gdp_cap', 'Kilotons of Co2', 'Metric Tons Per Capita']

# Dash App
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Clustering des Pays : Émissions de CO₂", style={'textAlign': 'center'}),

    # Sélecteur d'années
    dcc.Dropdown(
        id='year-selector',
        options=[{'label': year, 'value': year} for year in sorted(df['year'].unique())],
        value=df['year'].min(),
        multi=False,
        placeholder="Sélectionnez une année",
    ),

    # Graphiques
    dcc.Graph(id='pca-cluster'),
    dcc.Graph(id='co2-bar'),


    html.H1("Evolution dans le temps des émissions par continent. ", style={'textAlign': 'center'}),    
    # Graphique des émissions de CO2 par continent et par année
    dcc.Graph(
        id='emissions-over-time',
        figure=px.line(
            df_total_kCo2_Years.sort_values(by='Date'), 
            x='Date', 
            y='Kilotons of Co2',
            color='Region',
            title="Émissions de CO2 par continent au fil du temps"
        )
    ),

    # Graphique des émissions de CO2 par habitant par pays et par année
    dcc.Graph(
        id='metric-over-time',
        figure=px.line(
            df_total_metric_tons_Years.sort_values(by='Date'), 
            x='Date', 
            y='Metric Tons Per Capita',
            color='Region',
            title="Émissions de CO2 par habitant par pays au fil du temps"
        )
    ),

    html.H1("Représentation des pays et émissions CO2. ", style={'textAlign': 'center'}), 
    # Dropdown for date selection
    dcc.Dropdown(
        id='date-dropdown',
        options=[{'label': str(year), 'value': year} for year in years],
        value=years[0],
        placeholder='Select Year'
    ),

    # Map and Globe side-by-side
    html.Div([
        dcc.Graph(id='map-plot'),
        dcc.Graph(id='globe-plot')
    ], style={'display': 'flex'}),


])


@app.callback(
    [dependencies.Output('pca-cluster', 'figure'),
     dependencies.Output('co2-bar', 'figure'),
     dependencies.Output('map-plot', 'figure'),
     dependencies.Output('globe-plot', 'figure')],
    [dependencies.Input('year-selector', 'value'),
     dependencies.Input('date-dropdown', 'value')]
)
def update_graphs(selected_year, selected_date):
    # Filtrer les données par année
    filtered_df = df[df['year'] == selected_year]

    # PCA
    X = filtered_df[features].dropna()
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(X)
    filtered_df['PCA1'] = pca_result[:, 0]
    filtered_df['PCA2'] = pca_result[:, 1]

    # Clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    filtered_df['Cluster'] = kmeans.fit_predict(X)

    # PCA Scatter Plot
    pca_fig = px.scatter(
        filtered_df, x='PCA1', y='PCA2', color='Cluster', hover_name='country',
        title=f"PCA et Clustering pour l'année {selected_year}",
        labels={'Cluster': 'Cluster'}
    )

    # Top 10 pays émetteurs de CO2
    top_emitters = filtered_df.nlargest(10, 'Kilotons of Co2')
    co2_bar_fig = px.bar(
        top_emitters, x='country', y='Kilotons of Co2', color='country',
        title=f"Top 10 des Pays Émetteurs de CO2 en {selected_year}",
        labels={'Kilotons of Co2': 'Émissions de CO2 (kt)'}
    )

    # Map Plot
    map_figure = go.Figure(go.Scattermapbox(
        lat=filtered_df['latitude'],
        lon=filtered_df['longitude'],
        mode='markers',
        marker=dict(size=8, color=filtered_df['Cluster'], showscale=True),
        text=filtered_df['country'],
        hoverinfo='text'
    ))
    map_figure.update_layout(mapbox=dict(style="carto-positron", zoom=1), showlegend=False)

    # Globe Plot
    globe_figure = go.Figure(go.Scattergeo(
        lat=filtered_df['latitude'],
        lon=filtered_df['longitude'],
        mode='markers',
        marker=dict(size=8, color=filtered_df['Cluster'], showscale=True),
        text=filtered_df['country'],
        hoverinfo='text'
    ))
    globe_figure.update_geos(projection_type="orthographic")
    return pca_fig, co2_bar_fig, map_figure, globe_figure


def open_browser():
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open_new('http://127.0.0.1:1222/')

if __name__ == '__main__':
    Timer(1, open_browser).start()
    app.run_server(debug=True, port=1222)