from geopy.geocoders import Nominatim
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

# Function to get coordinates using geopy
geolocator = Nominatim(user_agent="geoapiExercises")

def get_coordinates(country):
    try:
        location = geolocator.geocode(country)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print(f"Error fetching coordinates for {country}: {e}")
    return None, None

# Add latitude and longitude based on country
df[['latitude', 'longitude']] = df['country'].apply(
    lambda x: pd.Series(get_coordinates(x))
)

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
