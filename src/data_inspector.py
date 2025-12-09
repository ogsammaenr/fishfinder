import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Görselleştirme ayarları
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

class DataInspector:
    def __init__(self, data_path="data/processed/final_dataset.csv"):
        self.data_path = data_path
        self.df = None

    def load_data(self):
        """CSV dosyasını yükler."""
        if not os.path.exists(self.data_path):
            print(f"❌ HATA: Veri dosyası bulunamadı ({self.data_path}).")
            print("Önce 'src/data_fetcher.py' çalıştırılmalı.")
            return False
        
        try:
            self.df = pd.read_csv(self.data_path)
            # Tarih sütununu datetime objesine çevir
            if 'time' in self.df.columns:
                self.df['time'] = pd.to_datetime(self.df['time'], format='mixed')

            print(f"✔ Veri yüklendi. Boyut: {self.df.shape}")
            return True
        except Exception as e:
            print(f"❌ Dosya okuma hatası: {e}")
            return False

    def generate_synthetic_fish_data(self):
        """
        Sütun Analizine Göre Özelleştirilmiş Puanlama:
        - thetao: Sıcaklık (En önemli faktör)
        - o2: Oksijen (Yaşam kaynağı)
        - zooc: Zooplankton (Doğrudan balık yemi)
        - vo/uo: Akıntı hızı (Aşırı akıntı balığı yorar)
        """
        print("\n[İŞLEM] Veri setine özel Balık Puanı (Fish Score) hesaplanıyor...")
        
        if self.df is None: return

        # 1. Başlangıç Puanı (Taban Puan: 40)
        # Her bölgenin yaşanabilir olduğunu varsayıyoruz.
        self.df['fish_score'] = 40.0

        # --- A. SICAKLIK (thetao) ---
        # Balıklar belirli sıcaklık aralığını sever.
        if 'thetao' in self.df.columns:
            temp = self.df['thetao']
            self.df.loc[(temp >= 20) & (temp <= 23), 'fish_score'] += 25
            
            self.df.loc[((temp >= 17) & (temp < 20)) | ((temp > 23) & (temp <= 25)), 'fish_score'] += 10
            
            self.df.loc[(temp < 17) | (temp > 25), 'fish_score'] -= 30

        # --- B. OKSİJEN (o2) ---
        # Oksijen ne kadar çoksa o kadar iyi.
        if 'o2' in self.df.columns:
            # Veri setindeki ortalamanın üstündeyse puan verelim.
            o2_mean = self.df['o2'].mean()
            self.df.loc[self.df['o2'] > o2_mean, 'fish_score'] += 15

        # --- C. BESİN KAYNAĞI (zooc - Zooplankton) ---
        # Bu en kritik veri. Balık "zooc" olan yere gider.
        if 'zooc' in self.df.columns:
            zooc = self.df['zooc']
            # Zooplanktonun en yoğun olduğu %25'lik dilime +20 puan 
            quantile_75 = zooc.quantile(0.75)
            self.df.loc[zooc > quantile_75, 'fish_score'] += 20
            
            # Ortalamanın üzerindeyse +10 puan
            self.df.loc[(zooc <= quantile_75) & (zooc > zooc.mean()), 'fish_score'] += 10

        # --- D. AKINTI HIZI (uo ve vo) ---
        # Akıntı hızını hesapla: sqrt(uo^2 + vo^2)
        if 'uo' in self.df.columns and 'vo' in self.df.columns:
            current_speed = np.sqrt(self.df['uo']**2 + self.df['vo']**2)
            self.df.loc[current_speed > 0.5, 'fish_score'] -= 15

        # --- E. TUZLULUK (so) ---
        # Aşırı tuzluluk veya çok düşük tuzluluk stresi artırır.
        if 'so' in self.df.columns:
            salt = self.df['so'] 
            self.df.loc[(salt >= 25) & (salt <= 30), 'fish_score'] += 5
            self.df.loc[((salt > 18) & (salt < 25)) | ((salt > 30) & (salt < 38)), 'fish_score'] += 3
            self.df.loc [(salt < 18) | (salt > 25), 'fish_score'] -= 10

        # 2. Gürültü ve Sınırlama
        # Biraz rastgelelik ekle (-5 ile +5 arası)
        noise = np.random.randint(-7, 7, size=len(self.df))
        self.df['fish_score'] += noise
        
        # Puanı 0-100 arasına sıkıştır
        self.df['fish_score'] = self.df['fish_score'].clip(0, 100)

        # 3. Kategorik Etiketleme (Labeling)
        # Yapay Zeka bunu tahmin etmeye çalışacak.
        self.df['fish_label'] = pd.cut(
            self.df['fish_score'], 
            bins=[-1, 25, 40, 60, 75, 100],
            labels=['Düşük', 'Orta Düşük', 'Orta', 'Orta Yüksek', 'Yüksek']
        )
        
        print("✔ Balık Puanı (fish_score) ve Etiketi (fish_label) eklendi.")
        print(f"  -> Yüksek Potansiyelli Alan Sayısı: {len(self.df[self.df['fish_label'] == 'Yüksek'])}")
        
        self.df.to_csv(self.data_path, index=False)
        print(f"✔ Dosya güncellendi: {self.data_path}")
    def inspect_columns(self):
        """Sütun isimlerini ve veri tiplerini basar."""
        print("\n--- SÜTUN ANALİZİ ---")
        print(self.df.dtypes)

    def plot_heatmap(self):
        """Korelasyon Matrisi (Hangi veri balıkla daha ilişkili?)"""
        print("\n[GRAFİK] Korelasyon haritası çiziliyor...")
        
        # Sadece sayısal sütunları al
        numeric_df = self.df.select_dtypes(include=[np.number])
        
        plt.figure(figsize=(12, 10))
        # Korelasyonu hesapla
        corr = numeric_df.corr()
        
        # Heatmap çiz
        sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.5)
        plt.title("Değişkenler Arası İlişki (Korelasyon Matrisi)")
        plt.tight_layout()
        plt.show()

    def plot_fish_distribution(self):
        """Balık puanının harita üzerindeki (Scatter) dağılımı (Varsa) veya Histogramı"""
        print("\n[GRAFİK] Balık dağılımı çiziliyor...")

        # Eğer koordinat verisi varsa Harita gibi çizelim
        if 'latitude' in self.df.columns and 'longitude' in self.df.columns:
            plt.figure(figsize=(10, 8))
            sc = plt.scatter(
                self.df['longitude'], 
                self.df['latitude'], 
                c=self.df['fish_score'], 
                cmap='viridis', 
                s=10, 
                alpha=0.7
            )
            plt.colorbar(sc, label='Tahmini Balık Puanı')
            plt.title("Harita Üzerinde Balık Bolluğu Dağılımı")
            plt.xlabel("Boylam (Longitude)")
            plt.ylabel("Enlem (Latitude)")
            plt.show()
        else:
            # Koordinat yoksa Histogram çiz
            plt.figure(figsize=(8, 5))
            sns.histplot(self.df['fish_score'], kde=True, bins=20, color='teal')
            plt.title("Balık Puanı Dağılımı")
            plt.show()

if __name__ == "__main__":
    inspector = DataInspector()
    
    if inspector.load_data():
        inspector.inspect_columns()
        
        # 1. Sentetik veriyi üret ve kaydet
        inspector.generate_synthetic_fish_data()
        
        # 2. Grafikleri Göster
        # Önce haritayı gösterir, kapatınca korelasyonu gösterir
        inspector.plot_fish_distribution()
        inspector.plot_heatmap()
