import numpy as np
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from global_land_mask import globe

class WeatherDataFetcher:
    """
    İki ayrı Open-Meteo API'sından (Forecast ve Marine)
    veri çeker ve bunları tek bir ham JSON dosyasında birleştirir.
    """



    def __init__(self, cache_hours=0):
        load_dotenv()

        # --- Yol Ayarları ---
        current_file = Path(__file__).resolve()
        project_root = current_file.parents[1]
        weather_data_file = "data/WeatherData.json"
        
        self.output_file = project_root / weather_data_file
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_expire_seconds = cache_hours * 3600

        # --- API İstemci Ayarları ---
        cache_session = requests_cache.CachedSession('.cache', expire_after=self.cache_expire_seconds)
        retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
        self.client = openmeteo_requests.Client(session=retry_session)

        # --- Koordinat Ayarları ---
        self.lat_min = float(os.getenv("LAT_MIN"))
        self.lat_max = float(os.getenv("LAT_MAX"))
        self.lon_min = float(os.getenv("LON_MIN"))
        self.lon_max = float(os.getenv("LON_MAX"))
        
        self.lat_step = 0.5
        self.lon_step = 0.5
        
        self.coords = self._generate_coords()
        print(f"[WeatherFetcher] Toplam nokta sayısı (kara dışı): {len(self.coords)}")

        # --- API URL ve Parametreler ---
        
        # 1. HAVA DURUMU API 
        self.forecast_api_url = "https://api.open-meteo.com/v1/forecast"
        self.forecast_params = {
            "hourly": [
                "pressure_msl",
                "wind_speed_10m",
                "wind_direction_10m",
                "temperature_2m"
            ],
            "forecast_days": 7,
            "timezone": "Europe/Istanbul"
        }
        
        # 2. DENİZ/DALGA API
        self.marine_api_url = "https://marine-api.open-meteo.com/v1/marine"
        self.marine_params = {
            "hourly": [
                "wave_height",
                "wave_direction",
                "wave_period"
            ],
            "forecast_days": 7,
            "timezone": "Europe/Istanbul"
        }



    def _generate_coords(self):
        """
        Koordinat ızgarasını oluşturur ve global-land-mask kullanarak
        SADECE DENİZ olan noktaları döndürür.
        """
        print("[WeatherFetcher] Koordinat ızgarası oluşturuluyor ve kara filtresi uygulanıyor...")
        
        lat_points = np.arange(self.lat_min, self.lat_max + self.lat_step, self.lat_step)
        lon_points = np.arange(self.lon_min, self.lon_max + self.lon_step, self.lon_step)

        land_mask = globe

        sea_coords = []
        total_points = 0
        
        # Tüm potansiyel noktaları döngüye al
        for lat in lat_points:
            for lon in lon_points:
                total_points += 1
                
                if not land_mask.is_land(lat, lon):
                    sea_coords.append((lat, lon))
        
        print(f"[WeatherFetcher] Toplam {total_points} noktadan {len(sea_coords)} adedi DENİZ olarak filtrelendi.")
        return sea_coords 



    def _is_cache_valid(self):
        """JSON dosyasının cache_expire_seconds süresinden yeni olup olmadığını kontrol eder."""
        if not self.output_file.exists():
            return False
        age = time.time() - os.path.getmtime(self.output_file)
        return age < self.cache_expire_seconds



    def _save_to_cache(self, df):
        """DataFrame'i JSON dosyasına kaydeder."""
        df.to_json(self.output_file, orient="records", indent=2, date_format="iso")



    def _fetch_api_data(self, url, params_base, params_list, lat, lon):
        """Belirli bir API'dan veri çekmek için yardımcı metot."""
        try:
            params_full = {**params_base, "latitude": lat, "longitude": lon}
            response = self.client.weather_api(url=url, params=params_full)
            hourly = response[0].Hourly()

            data_dict = {
                "date": pd.date_range(
                    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                    end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=hourly.Interval()),
                    inclusive="left"
                ).strftime("%Y-%m-%d %H:%M")
            }
            
            for i, var_name in enumerate(params_list):
                data_dict[var_name] = hourly.Variables(i).ValuesAsNumpy()
                
            data_dict["latitude"] = lat
            data_dict["longitude"] = lon

            return pd.DataFrame(data_dict)

        except Exception as e:
            print(f"[HATA] {url} adresinden {lat}, {lon} için veri çekilemedi: {e}")
            return None



    def _fetch_and_save_data(self):
        """
        İki API'dan da veri çeker, bunları birleştirir ve kaydeder.
        """
        print("🌤 [WeatherFetcher] Yeni HAVA ve DALGA verisi alınıyor (2 API)...")
        all_merged_data = []

        for lat, lon in self.coords:
            # 1. Hava durumu verisini çek (Forecast API)
            forecast_df = self._fetch_api_data(
                self.forecast_api_url, 
                self.forecast_params, 
                self.forecast_params["hourly"], 
                lat, lon
            )
            
            # 2. Dalga verisini çek (Marine API)
            marine_df = self._fetch_api_data(
                self.marine_api_url, 
                self.marine_params, 
                self.marine_params["hourly"], 
                lat, lon
            )
            
            # 3. İki DataFrame'i birleştir
            if forecast_df is not None and marine_df is not None:
                # 'date', 'latitude', 'longitude' ortak sütunları üzerinden birleştir
                merged_df = pd.merge(forecast_df, marine_df, on=["date", "latitude", "longitude"])
                all_merged_data.append(merged_df)
            else:
                print(f"[UYARI] {lat}, {lon} için veri birleştirme atlandı (API hatası).")

        # Tüm koordinatlardan gelen birleşik verileri tek bir DataFrame yap
        final_df = pd.concat(all_merged_data, ignore_index=True)
        
        self._save_to_cache(final_df)
        print("[WeatherFetcher] Hava/Dalga verisi başarıyla indirildi ve birleştirildi.")
        return final_df



    def fetch_data(self):
        """
        Ana public metot. DataManager tarafından çağrılır.
        Verinin JSON dosyasına indirilmiş/güncel olduğundan emin olur.
        """
        if self._is_cache_valid():
            print(f"[WeatherFetcher] Birleşik Hava/Dalga verisi güncel: {self.output_file}")
            return
        
        # Cache geçerli değilse veya yoksa, veriyi yeniden çek
        self._fetch_and_save_data()

if __name__ == "__main__":
    fetcher = WeatherDataFetcher()
    fetcher.fetch_data()
