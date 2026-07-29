import geopandas as gpd
import matplotlib.pyplot as plt

def plot_nyc_boroughs():
    # URL for the NYC Borough Boundaries (GeoJSON format)
    url = "https://data.cityofnewyork.us/api/geospatial/t76b-m8v7?method=export&format=GeoJSON"
    
    print("Fetching NYC borough data...")
    # Load the spatial data into a GeoDataFrame
    nyc = gpd.read_file(url)
    
    # Initialize the plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Plot the boroughs
    # 'column' specifies which data field to color by (boro_name)
    # 'cmap' sets the color palette
    nyc.plot(column='boro_name', 
             ax=ax, 
             legend=True, 
             cmap='viridis', 
             edgecolor='black', 
             linewidth=0.5)
    
    # Adding aesthetics
    ax.set_title('New York City Boroughs', fontsize=16)
    ax.set_axis_off()  # Hides the latitude/longitude coordinates for a cleaner look
    
    # Label each borough
    for x, y, label in zip(nyc.geometry.centroid.x, nyc.geometry.centroid.y, nyc.boro_name):
        ax.text(x, y, label, fontsize=10, fontweight='bold', ha='center')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_nyc_boroughs()