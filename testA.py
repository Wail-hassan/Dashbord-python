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
data_origin = 'Carbon_(CO2)_Emissions_by_Country.csv'
data_file = 'data_CO2_GAP.csv'
df_origin = pd.read_csv(data_origin)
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
