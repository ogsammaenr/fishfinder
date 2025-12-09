import os
import glob
import pandas as pd
import xarray as xr
import numpy as np

# Renkli çıktılar için (Terminale renk katar)
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'

def check_raw_files(raw_dir="data/raw"):
    print(f"\n{YELLOW}--- 1. ADIM: HAM DOSYA KONTROLÜ (.nc) ---{RESET}")
    
    if not os.path.exists(raw_dir):
        print(f"{RED}❌ Klasör bulunamadı: {raw_dir}{RESET}")
        return False
    
    nc_files = glob.glob(os.path.join(raw_dir, "*.nc"))
    
    if not nc_files:
        print(f"{RED}❌ Hiç .nc dosyası yok! İndirme başarısız olmuş.{RESET}")
        return False
    
    print(f"{GREEN}✔ {len(nc_files)} adet .nc dosyası bulundu.{RESET}")
    for f in nc_files:
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"  -> {os.path.basename(f)} ({size_mb:.2f} MB)")
        
        # Dosya bozuk mu diye test et
        try:
            with xr.open_dataset(f) as ds:
                pass # Sadece açıp kapatıyoruz
        except Exception as e:
            print(f"{RED}  ❌ Dosya BOZUK: {f} -> {e}{RESET}")
            return False

    return True

def check_processed_data(processed_path="data/processed/final_dataset.csv"):
    print(f"\n{YELLOW}--- 2. ADIM: İŞLENMİŞ DOSYA KONTROLÜ (CSV) ---{RESET}")
    
    if not os.path.exists(processed_path):
        print(f"{RED}❌ Final CSV dosyası yok! Birleştirme (Merge) aşaması çalışmamış.{RESET}")
        return False
    
    try:
        df = pd.read_csv(processed_path)
    except Exception as e:
        print(f"{RED}❌ CSV dosyası okunamadı: {e}{RESET}")
        return False

    # 1. Boyut Kontrolü
    if df.empty:
        print(f"{RED}❌ CSV dosyası BOŞ!{RESET}")
        return False
    
    print(f"{GREEN}✔ CSV başarıyla okundu.{RESET}")
    print(f"  -> Satır Sayısı: {len(df)}")
    print(f"  -> Sütun Sayısı: {len(df.columns)}")
    
    # 2. Sütun Kontrolü (Fiziksel + Biyolojik + Hava Durumu var mı?)
    cols = df.columns.tolist()
    print(f"  -> Sütunlar: {cols}")
    
    # Kritik sütunları kontrol et (Örnek isimler)
    required_keywords = ['thetao'] # Sıcaklık ve Rüzgar kesin olmalı
    missing = [key for key in required_keywords if key not in df.columns]
    
    if missing:
        print(f"{RED}❌ Kritik sütunlar eksik: {missing}{RESET}")
        print(f"{YELLOW}İPUCU: Sütun isimleri 'temp' yerine 'thetao' olabilir, kontrol et.{RESET}")
    else:
        print(f"{GREEN}✔ Kritik veri sütunları mevcut.{RESET}")

    # 3. Doluluk Oranı (NaN Kontrolü)
    print(f"\n{YELLOW}--- 3. ADIM: BOŞLUK (NaN) ANALİZİ ---{RESET}")
    total_cells = len(df)
    nan_report = df.isnull().sum()
    
    has_critical_nans = False
    for col, nan_count in nan_report.items():
        if nan_count > 0:
            percent = (nan_count / total_cells) * 100
            color = RED if percent > 50 else YELLOW # %50'den fazla boşsa kırmızı alarm
            print(f"{color}  -> {col}: {nan_count} adet boş (%{percent:.1f}){RESET}")
            has_critical_nans = True
    
    if not has_critical_nans:
        print(f"{GREEN}✔ Harika! Veri setinde hiç boşluk (NaN) yok.{RESET}")
    else:
        print(f"{YELLOW}UYARI: Bazı sütunlarda boşluklar var. Interpolasyon ayarlarını gözden geçir.{RESET}")

    # 4. Örnek Veri Göster
    print(f"\n{YELLOW}--- 4. ADIM: ÖRNEK VERİ (İlk 3 Satır) ---{RESET}")
    print(df.head(3).to_string())

    return True

if __name__ == "__main__":
    print("TEST BAŞLIYOR...\n")
    
    # Sırayla kontrolleri çalıştır
    raw_ok = check_raw_files()
    if raw_ok:
        check_processed_data()
    else:
        print(f"\n{RED}HAM DOSYALAR EKSİK OLDUĞU İÇİN CSV KONTROLÜNE GEÇİLEMEDİ.{RESET}")