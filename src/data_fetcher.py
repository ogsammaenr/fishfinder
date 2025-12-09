import os
import glob
import requests
import xarray as xr
import pandas as pd
import copernicusmarine
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

class DataFetcher:
    def __init__(self, raw_dir = "./data/raw", processed_dir="./data/processed"):
        load_dotenv()

        self.username = os.getenv("COPERNICUS_USERNAME")
        self.password = os.getenv("COPERNICUS_PASSWORD")

        self.lat_min = os.getenv("LAT_MIN")
        self.lat_max = os.getenv("LAT_MAX")
        self.lon_min = os.getenv("LON_MIN")
        self.lon_max = os.getenv("LON_MAX")

        self.raw_dir = raw_dir
        self.output_dir = raw_dir
        self.processed_dir = processed_dir

        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def __log_dataset(self, name, variables):
        print(f"[INFO] '{name}' veri seti indiriliyor... -> {variables}")


    def downloadSeaData(self, start, end):
        """
        Verileri Copernicus API si ile indirir
        """
        try:

            self.__log_dataset("Physical", ["so", "thetao", "uo", "vo", "zos"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
                dataset_version="202406",
                username= self.username,
                password = self.password,
                variables=["so", "thetao", "uo", "vo", "zos"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.49402499198913574,
                maximum_depth=0.49402499198913574,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir
            )

            self.__log_dataset("Carbon", ["dissic", "ph", "talk"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["dissic", "ph", "talk"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max), 
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )

            self.__log_dataset("CO2", ["spco2"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-co2_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["spco2"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )

            self.__log_dataset("Nutrients", ["fe", "no3", "po4", "si"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["fe", "no3", "po4", "si"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )

            self.__log_dataset("Optics", ["kd"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-optics_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["kd"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )

            self.__log_dataset("Phytoplankton", ["chl", "phyc"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["chl", "phyc"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )

            self.__log_dataset("Biology", ["nppv", "o2"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m",
                dataset_version="202311",
                username= self.username,
                password = self.password,
                variables=["nppv", "o2"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir

            )  

            self.__log_dataset("Zooplankton", ["zooc"])
            copernicusmarine.subset(
                dataset_id="cmems_mod_glo_bgc-plankton_anfc_0.25deg_P1D-m",
                dataset_version="202411",
                username= self.username,
                password = self.password,
                variables=["zooc"],
                minimum_longitude=float(self.lon_min),
                maximum_longitude=float(self.lon_max),
                minimum_latitude=float(self.lat_min),
                maximum_latitude=float(self.lat_max),
                start_datetime= start,
                end_datetime= end,
                minimum_depth=0.4940253794193268,
                maximum_depth=318.12744140625,
                coordinates_selection_method="strict-inside",
                netcdf_compression_level=1,
                disable_progress_bar=True,
                output_directory=self.output_dir
            )
            print("[INFO] Tüm deniz verileri indirildi.")
            return True
        except Exception as e:
            print(f"[ERROR]Copernicus indirme hatası: {e}")
            return False

    
    def process_and_merge_nc_files(self):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] En yüksek çözünürlük tespit ediliyor ve eşitleniyor...")
        nc_files = glob.glob(os.path.join(self.output_dir, "*.nc"))
        
        if not nc_files:
            print("❌ İşlenecek .nc dosyası bulunamadı!")
            return None

        # --- ADIM 1: GERÇEK MASTER DOSYAYI BUL (İsme göre değil, Boyuta göre) ---
        master_file = None
        max_pixels = 0
        
        print("  -> Dosyalar taranıyor...")
        for f in nc_files:
            try:
                # Dosyayı meta verisiyle aç (hızlıdır, veriyi belleğe yüklemez)
                ds = xr.open_dataset(f)
                
                # Enlem/Boylam isimlerini bul (lat/latitude farkı olabilir)
                lat_name = 'latitude' if 'latitude' in ds.coords else 'lat'
                lon_name = 'longitude' if 'longitude' in ds.coords else 'lon'
                
                if lat_name in ds.coords and lon_name in ds.coords:
                    # Toplam nokta sayısını hesapla
                    num_pixels = ds[lat_name].size * ds[lon_name].size
                    print(f"     * {os.path.basename(f)} -> {num_pixels} nokta")
                    
                    if num_pixels > max_pixels:
                        max_pixels = num_pixels
                        master_file = f
                ds.close()
            except Exception as e:
                print(f"     ! Hata ({os.path.basename(f)}): {e}")

        if not master_file:
            print("❌ Uygun bir master dosya bulunamadı.")
            return None

        print(f"  -> SEÇİLEN REFERANS (MASTER): {os.path.basename(master_file)}")

        try:
            # --- ADIM 2: MASTER DOSYAYI YÜKLE ---
            ds_master = xr.open_dataset(master_file)
            
            # Derinlik temizliği
            if 'depth' in ds_master.coords:
                ds_master = ds_master.isel(depth=0).drop_vars('depth', errors='ignore')
            
            # --- ADIM 3: DİĞERLERİNİ MASTER'A UYDUR (INTERPOLATION) ---
            merged_ds = ds_master
            
            for file in nc_files:
                if file == master_file: continue # Kendisini tekrar ekleme
                
                print(f"  -> Eşleniyor (Interpolation): {os.path.basename(file)}")
                ds_other = xr.open_dataset(file)
                
                if 'depth' in ds_other.coords:
                    ds_other = ds_other.isel(depth=0).drop_vars('depth', errors='ignore')
                
                # Master ızgarasına oturt
                ds_aligned = ds_other.interp_like(ds_master, method="nearest")
                
                # Birleştir
                merged_ds = xr.merge([merged_ds, ds_aligned], compat='override')

            # --- ADIM 4: TABLOYA ÇEVİR VE KAYDET ---
            print("  -> Tabloya dönüştürülüyor (Bu işlem biraz sürebilir)...")
            df = merged_ds.to_dataframe().reset_index()

            # Gereksiz sütun temizliği
            for col in ['depth', 't', 'z', 'bnds', 'spatial_ref']:
                if col in df.columns:
                    df = df.drop(columns=[col])

            df = df.dropna() # Boşlukları temizle
            
            # Çıktı Kontrolü: Latitude farklarına bak
            if 'latitude' in df.columns and len(df) > 1:
                lat_diff = df['latitude'].diff().abs()
                # 0 olmayan en küçük farkı bul
                min_diff = lat_diff[lat_diff > 0.0001].min()
                print(f"  -> Tespit edilen çözünürlük adımı: {min_diff:.4f} derece")
                

            save_path = os.path.join(self.processed_dir, "final_dataset.csv")
            df.to_csv(save_path, index=False)
            print(f"✔ İŞLEM TAMAM! Kaydedildi: {save_path}")
            print(f"  Toplam Satır: {len(df)}")
            
            return df

        except Exception as e:
            print(f"❌ Kritik Hata: {e}")
            import traceback
            traceback.print_exc()
            return None

if __name__ == "__main__":
    print("indirme işlemi başlıyor")
    df = DataFetcher()

    now = datetime.utcnow()
    start_datetime = now.strftime("%Y-%m-%dT%H:%M:%S")
    end_datetime = (now + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S")

    #df.downloadSeaData(start_datetime, end_datetime)

    df.process_and_merge_nc_files()