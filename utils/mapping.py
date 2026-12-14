import os
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib.transforms import offset_copy
from owslib.wms import WebMapService
import shapely.geometry as sgeom

class StationsMap:
    def __init__(self, stations_dict, event_loc=None):
        """
        :param stations_dict: Dict of {station_name: (lat, lon)} or similar
        :param event_loc: Optional (lat, lon) tuple for event epicenter
        """
        self.__stations_dict = stations_dict
        self.event_loc = event_loc
        
        # Config
        self.map_service_url = 'https://gis.ngdc.noaa.gov/arcgis/services/gebco08_hillshade/MapServer/WMSServer'
        # self.map_service_url = 'https://www.gebco.net/data_and_products/gebco_web_services/2020/mapserv?'
        self.map_layer = 'GEBCO_08 Hillshade'
        
    def plot(self):
        """
        Generate and return a Matplotlib Figure object
        """
        # Prepare data
        lats = []
        lons = []
        names = []
        for name, coords in self.__stations_dict.items():
            names.append(name)
            lats.append(float(coords[0]))
            lons.append(float(coords[1]))
            
        # Determine extent
        if lats and lons:
            xmin, xmax = min(lons) - 4, max(lons) + 4
            ymin, ymax = min(lats) - 4, max(lats) + 4
        else:
            xmin, xmax, ymin, ymax = -180, 180, -90, 90

        # Create Figure
        proj = ccrs.PlateCarree()
        fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=proj), figsize=(12, 10))
        
        ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())

        # 1. Base Map (WMS or Fallback)
        try:
            # GEBCO or ETOPO WMS
            # Using NOAA NGDC WMS as it's often reliable for ETOPO1
            wms_url = 'https://gis.ngdc.noaa.gov/arcgis/services/gebco08_hillshade/MapServer/WMSServer'
            # Fallback URL if above fails in some envs
            # wms_url = "http://ows.emodnet-bathymetry.eu/wms" 
            
            wms = WebMapService(wms_url)
            ax.add_wms(wms, 'GEBCO_08 Hillshade')
            
        except Exception as e:
            print(f"Map service error: {e}")
            # Fallback to standard features
            ax.add_feature(cfeature.LAND, facecolor='wheat')
            ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
            ax.stock_img()

        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)

        # 2. Plot Stations
        geodetic_transform = ccrs.PlateCarree()._as_mpl_transform(ax)
        text_transform = offset_copy(geodetic_transform, units='dots', x=-25)
        
        # Plot triangles
        ax.scatter(lons, lats, s=40, marker="^", color='red', edgecolor='k', alpha=0.9, 
                   transform=ccrs.PlateCarree(), label='Station', zorder=10)
        
        # Labels
        for name, lon, lat in zip(names, lons, lats):
             ax.text(lon, lat, name, verticalalignment='center', horizontalalignment='right',
                     transform=text_transform, fontsize=9, fontweight='bold',
                     bbox=dict(facecolor='sandybrown', alpha=0.6, boxstyle='round,pad=0.2'))

        # 3. Plot Event
        if self.event_loc:
            elat, elon = self.event_loc
            ax.scatter(elon, elat, s=150, marker="*", color='white', edgecolor='black', 
                       transform=ccrs.PlateCarree(), label='Event', zorder=11)

        # 4. Gridlines
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.4, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        
        # 5. Global Inset Map
        # Position: Top Right
        left, bottom, width, height = [0.68, 0.68, 0.25, 0.25]
        ax2 = fig.add_axes([left, bottom, width, height], projection=ccrs.PlateCarree())
        
        # Inset extent (Global)
        ax2.set_global()
        ax2.add_feature(cfeature.LAND, facecolor='beige')
        ax2.add_feature(cfeature.OCEAN, facecolor='white') # Clean look
        ax2.coastlines(linewidth=0.5)
        
        # Extent Box
        extent_box = sgeom.box(xmin, ymin, xmax, ymax)
        ax2.add_geometries([extent_box], ccrs.PlateCarree(), facecolor='none', 
                          edgecolor='blue', linewidth=1.5)
        
        # Main Title
        # plt.title("Station Distribution")
        
        plt.close(fig) # prevent double display
        return fig
