import os
from threading import Timer
import webbrowser
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dependencies

# Load dataset
data_file = 'combined_gapminder_emissions.csv'
df = pd.read_csv(data_file)

# Add latitude and longitude based on country
country_coordinates = {
    'Afghanistan': (33.93911, 67.709953),
    'Albania': (41.153332, 20.168331),
    'Algeria': (28.033886, 1.659626),
    'Angola': (-11.202692, 17.873887),
    'Argentina': (-38.416097, -63.616672),
    'Australia': (-25.274398, 133.775136),
    'Austria': (47.516231, 14.550072),
    'Bangladesh': (23.684994, 90.356331),
    'Belgium': (50.503887, 4.469936),
    'Brazil': (-14.235004, -51.92528),
    'Canada': (56.130366, -106.346771),
    'China': (35.86166, 104.195397),
    'France': (46.603354, 1.888334),
    'Germany': (51.165691, 10.451526),
    'India': (20.593684, 78.96288),
    'Indonesia': (-0.789275, 113.921327),
    'Italy': (41.87194, 12.56738),
    'Japan': (36.204824, 138.252924),
    'Mexico': (23.634501, -102.552784),
    'Nigeria': (9.081999, 8.675277),
    'Pakistan': (30.375321, 69.345116),
    'Russia': (61.52401, 105.318756),
    'South Africa': (-30.559482, 22.937506),
    'United Kingdom': (55.378051, -3.435973),
    'United States': (37.09024, -95.712891),
    # Add more countries as needed
}

def add_coordinates(row):
    coords = country_coordinates.get(row['country'], (None, None))
    return pd.Series({'latitude': coords[0], 'longitude': coords[1]})

df[['latitude', 'longitude']] = df.apply(add_coordinates, axis=1)

# Preprocessing: Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Extract unique years for dropdown selection
years = sorted(df['year'].unique())

# PCA Analysis
features = ['population', 'life_exp', 'gdp_cap', 'Kilotons of Co2', 'Metric Tons Per Capita']
X = df[features]
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X)
df['PCA1'] = pca_result[:, 0]
df['PCA2'] = pca_result[:, 1]

# KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Dash Application
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Analyse Exploratoire : Émissions de CO2 et Développement", style={'textAlign': 'center'}),

    # Dropdown for year selection
    dcc.Dropdown(
        id='year-dropdown',
        options=[{'label': str(year), 'value': year} for year in years],
        value=years[0],
        placeholder='Select Year'
    ),

    # PCA Scatter Plot
    dcc.Graph(id='pca-scatter'),

    # GDP vs Emissions Scatter Plot
    dcc.Graph(id='gdp-emissions'),

    # Map and Globe side-by-side
    html.Div([
        dcc.Graph(id='map-plot'),
        dcc.Graph(id='globe-plot')
    ], style={'display': 'flex'})
])

@app.callback(
    [dependencies.Output('pca-scatter', 'figure'),
     dependencies.Output('gdp-emissions', 'figure'),
     dependencies.Output('map-plot', 'figure'),
     dependencies.Output('globe-plot', 'figure')],
    [dependencies.Input('year-dropdown', 'value')]
)
def update_views(selected_year):
    filtered_df = df[df['year'] == selected_year]

    # PCA Scatter Plot
    pca_figure = px.scatter(
        filtered_df, x='PCA1', y='PCA2', color='Cluster', hover_name='country',
        title='Projection PCA avec Clustering'
    )

    # GDP vs Emissions Scatter Plot
    gdp_figure = px.scatter(
        filtered_df, x='gdp_cap', y='Kilotons of Co2', size='population',
        color='Cluster', hover_name='country', log_x=True,
        title="PIB par habitant vs Émissions de CO2"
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

    return pca_figure, gdp_figure, map_figure, globe_figure

def open_browser():
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open_new('http://127.0.0.1:1222/')

if __name__ == '__main__':
    Timer(1, open_browser).start()
    app.run_server(debug=True, port=1222)
