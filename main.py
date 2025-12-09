import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

# Kendi yazdığımız modülleri çağırıyoruz
try:
    from src.data_fetcher import DataFetcher
    from src.data_inspector import DataInspector
    from src.predictor import FishPredictor
except ImportError as e:
    print(f"HATA: Modüller bulunamadı! Lütfen dosya yapısının doğru olduğundan emin olun.\nDetay: {e}")
    sys.exit(1)

# Renkli terminal çıktıları için (Linux/Mac'te çalışır, Windows'ta da genelde desteklenir)
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def clear_screen():
    """Terminal ekranını temizler."""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_banner():
    """Programın başlığını basar."""
    clear_screen()
    print(Colors.BLUE + Colors.BOLD + """
    ===================================================
       🐟  BALIK BOLLUĞU TAHMİN SİSTEMİ (FISHFINDER) 
           (AI Powered Marine Analysis Tool)
    ===================================================
    """ + Colors.ENDC)

def get_user_coordinates():
    """Kullanıcıdan koordinat alır."""
    print(Colors.HEADER + "\n--- KOORDİNAT GİRİŞİ ---" + Colors.ENDC)
    print("Tahmin yapmak istediğiniz konumu giriniz.")
    try:
        lat = float(input("Enlem (Latitude) [Örn: 38.45]: "))
        lon = float(input("Boylam (Longitude) [Örn: 26.95]: "))
        return lat, lon
    except ValueError:
        print(Colors.FAIL + "Hata: Lütfen geçerli bir sayı girin." + Colors.ENDC)
        return None, None

def main():
    # Sınıfları Başlat
    # .env veya kütüphane hatası varsa burada yakalayalım
    try:
        fetcher = DataFetcher()
        inspector = DataInspector()
        predictor = FishPredictor()
    except Exception as e:
        print(Colors.FAIL + f"\nKritik Başlatma Hatası: {e}" + Colors.ENDC)
        print("Lütfen .env dosyasını, 'data' klasörünü ve kütüphaneleri kontrol edin.")
        return

    while True:
        print_banner()
        print("1. 📡 Verileri Güncelle (İndir & Birleştir)")
        print("2. 📊 Veri Analizi ve Etiketleme (Grafikler)")
        print("3. 🧠 Yapay Zeka Modelini Eğit (Random Forest)")
        print(f"4. 🎣 {Colors.GREEN}TAHMİN YAP (Koordinat ile){Colors.ENDC}")
        print("5. ❌ Çıkış")
        
        choice = input(Colors.WARNING + "\nSeçiminiz (1-5): " + Colors.ENDC)

        # --- SEÇENEK 1: VERİ GÜNCELLEME ---
        if choice == '1':
            print(Colors.BLUE + "\n[1] Veri Güncelleme Başlatılıyor..." + Colors.ENDC)
            
            # Son 2 günün verisini çekelim (Demo için güvenli aralık)
            now = datetime.now(timezone.utc)
            start_date = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S")
            end_date = now.strftime("%Y-%m-%dT%H:%M:%S")
            
            # İndir
            print(f"Tarih Aralığı: {start_date} - {end_date}")

            #success = fetcher.downloadSeaData(start_date, end_date)
            
            success = True

            if success:
                # İşle ve Birleştir
                fetcher.process_and_merge_nc_files()
            
            input("\nDevam etmek için Enter'a basın...")

        # --- SEÇENEK 2: ANALİZ VE ETİKETLEME ---
        elif choice == '2':
            print(Colors.BLUE + "\n[2] Veri Analizi Başlatılıyor..." + Colors.ENDC)
            
            if inspector.load_data():
                # Sentetik etiketleri (fish_label) üret/güncelle
                inspector.generate_synthetic_fish_data() 
                
                print(Colors.GREEN + "Grafikler hazırlanıyor, lütfen açılan pencereleri inceleyin..." + Colors.ENDC)
                # Haritayı göster
                inspector.plot_fish_distribution()
                # inspector.plot_heatmap()
            
            input("\nDevam etmek için Enter'a basın...")

        # --- SEÇENEK 3: MODEL EĞİTİMİ ---
        elif choice == '3':
            print(Colors.BLUE + "\n[3] Model Eğitimi Başlatılıyor..." + Colors.ENDC)
            predictor.train_model()
            input("\nDevam etmek için Enter'a basın...")

        # --- SEÇENEK 4: TAHMİN  ---
        elif choice == '4':
            print(Colors.BLUE + "\n[4] Tahmin Modu" + Colors.ENDC)
            
            # Model dosyası var mı?
            if not os.path.exists("models/fish_model.pkl"):
                print(Colors.FAIL + "HATA: Eğitilmiş model (fish_model.pkl) bulunamadı!" + Colors.ENDC)
                print("Lütfen önce 3. seçeneği kullanarak modeli eğitin.")
                input("Devam..."); continue

            # Kullanıcıdan konum al
            target_lat, target_lon = get_user_coordinates()
            if target_lat is None: continue

            
            print("Veri tabanında en yakın deniz koşulları taranıyor...")
            if not inspector.load_data(): continue
            df = inspector.df
            
            if df is None or df.empty:
                print(Colors.FAIL + "Veri seti boş." + Colors.ENDC)
                continue
            
            

            # Öklid mesafesi hesapla
            distances = (df['latitude'] - target_lat)**2 + (df['longitude'] - target_lon)**2
            nearest_idx = distances.idxmin() 
            nearest_row = df.loc[nearest_idx]
            min_dist = distances.min()
            
            # Mesafe kontrolü 
            if min_dist > 0.5: 
                print(Colors.WARNING + f"\nUYARI: Girdiğiniz koordinat, eldeki veri haritasının çok dışında!" + Colors.ENDC)
                print(f"En yakın veri noktası: {nearest_row['latitude']:.4f}, {nearest_row['longitude']:.4f}")
                print("Sonuçlar hatalı olabilir.")
            
            # --- Bulunan ortam konuşllarını ekrana bas ---
            
            # Akıntı Hızını Hesapla (Vektörel Hız -> Büyüklük)
            current_speed = 0.0
            if 'uo' in nearest_row and 'vo' in nearest_row:
                current_speed = np.sqrt(nearest_row['uo']**2 + nearest_row['vo']**2)

            print(Colors.GREEN + "\n📊 DETAYLI DENİZ RAPORU:" + Colors.ENDC)
            print("-" * 45)
            print(f"📍 Analiz Edilen Konum: {nearest_row['latitude']:.4f}, {nearest_row['longitude']:.4f}")
            print("-" * 45)
            
            print(Colors.CYAN + "🌊 [Fiziksel Durum]" + Colors.ENDC)
            print(f"   🌡️  Su Sıcaklığı:    {nearest_row.get('thetao', 0):.2f} °C")
            print(f"   🧂 Tuzluluk:       {nearest_row.get('so', 0):.2f} PSU")
            print(f"   🌊 Akıntı Hızı:    {current_speed:.3f} m/s")
            print(f"   📏 Deniz Seviyesi: {nearest_row.get('zos', 0):.3f} m")

            print(Colors.CYAN + "\n🧪 [Biyolojik ve Kimyasal Durum]" + Colors.ENDC)
            print(f"   💨 Çözünmüş Oksijen: {nearest_row.get('o2', 0):.2f} mmol/m³")
            print(f"   🦠 Zooplankton:      {nearest_row.get('zooc', 0):.4f} g/m³")
            chl_val = nearest_row.get('chl', nearest_row.get('phyc', 0))
            print(f"   🌿 Klorofil/Plankton:{chl_val:.4f} mg/m³")
            print(f"   🧪 pH Değeri:        {nearest_row.get('ph', 0):.2f}")
            print(f"   🌱 Nitrat (Besin):   {nearest_row.get('no3', 0):.4f} mmol/m³")
            
            print("-" * 45)
            # Tahmin için veriyi hazırla (Modelin istemediği sütunları çıkar)
            input_data = nearest_row.to_dict()
            for col in ['time', 'fish_score', 'fish_label']:
                 if col in input_data: del input_data[col]
            
            # -- Test İçin Veri Manipülasyonu --
            # input_data['thetao'] = 22.0  
            # input_data['o2'] = 1.0       
            # input_data['zooc'] = 0.5     
            
            # Predictor sınıfına gönder
            try:
                result, confidence = predictor.predict_new_data(input_data)
                
                print(Colors.HEADER + "\n---------------------------------------")
                print(f"🐟 TAHMİN SONUCU: {result.upper()}")
                print(f"🎯 Güven Oranı:   %{confidence:.2f}")
                print("---------------------------------------" + Colors.ENDC)
                
    

            except Exception as e:
                print(Colors.FAIL + f"Tahmin motoru hatası: {e}" + Colors.ENDC)

            input("\nAna menüye dönmek için Enter'a basın...")

        elif choice == '5':
            print("Çıkış yapılıyor... Rastgele!")
            sys.exit()
            
        else:
            print(Colors.FAIL + "Geçersiz seçim!" + Colors.ENDC)
            input("Devam...")

if __name__ == "__main__":
    main()