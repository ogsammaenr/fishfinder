import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

class FishPredictor:
    def __init__(self, data_path="data/processed/final_dataset.csv", model_dir="models"):
        self.data_path = data_path
        self.model_dir = model_dir
        self.model = None
        self.le = LabelEncoder() # Etiketleri (Yüksek/Düşük) sayıya çevirmek için
        
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_path = os.path.join(self.model_dir, "fish_model.pkl")

    def load_and_prepare_data(self):
        """Veriyi yükler, X (Özellikler) ve y (Hedef) olarak ayırır."""
        if not os.path.exists(self.data_path):
            print(f"❌ Veri dosyası yok: {self.data_path}")
            return None, None

        df = pd.read_csv(self.data_path)
        
        # Gereksiz veya "Kopya" sütunları çıkar
        # time: Model genelde zamana değil koşullara baksın isteriz (Demo için)
        # fish_score: Bunu verirsek kopya çekmiş olur, cevabın ta kendisi!
        # fish_label: Bu zaten hedefimiz.
        drop_cols = ['time', 'fish_score', 'fish_label']
        
      
        # Mevcut sütunlardan sadece df'de olanları düşür (hata vermesin)
        cols_to_drop = [c for c in drop_cols if c in df.columns]
        
        X = df.drop(columns=cols_to_drop)
        y = df['fish_label'] # Hedef (Yüksek, Orta, Düşük)

        # Kategorik verileri sayıya çevir (Düşük=0, Orta=1, Yüksek=2 gibi)
        # Bazı durumlarda LabelEncoder sıralamayı karıştırabilir ama demo için uygundur.
        y_encoded = self.le.fit_transform(y)
        
        print(f"✔ Veri Hazır.")
        print(f"  -> Girdi (X) Özellikleri: {list(X.columns)}")
        print(f"  -> Hedef (y) Sınıfları: {list(self.le.classes_)}")
        
        return X, y_encoded

    def train_model(self):
        """Modeli eğitir ve başarı oranını gösterir."""
        print("\n[YAPAY ZEKA] Model eğitimi başlıyor...")
        
        X, y = self.load_and_prepare_data()
        if X is None: return

        # 1. Veriyi Böl: %80 Eğitim, %20 Test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 2. Modeli Seç: Random Forest (Rastgele Orman)
        # 100 tane karar ağacı kurup ortak karar verecek.
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # 3. EĞİTİM (FIT): İşte makine öğrenmesi tam olarak burası!
        self.model.fit(X_train, y_train)
        print("✔ Model eğitildi.")

        # 4. TEST ET: Görmediği verilerle sınav yapalım
        y_pred = self.model.predict(X_test)
        
        # 5. Sonuçları Raporla
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n🎯 MODEL BAŞARISI (Accuracy): %{accuracy * 100:.2f}")
        
        print("\n--- Detaylı Rapor ---")
        # Raporu okunaklı hale getirelim
        target_names = [str(cls) for cls in self.le.classes_]
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        # 6. Modeli Kaydet (Daha sonra kullanmak için)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.le, os.path.join(self.model_dir, "label_encoder.pkl")) # Etiket çeviriciyi de kaydet
        print(f"💾 Model kaydedildi: {self.model_path}")

        # 7. Görselleştirme (Confusion Matrix)
        self.plot_confusion_matrix(y_test, y_pred, target_names)

    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Modelin nerede hata yaptığını gösteren matris."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Tahmin Edilen')
        plt.ylabel('Gerçek Olan')
        plt.title('Hata Matrisi (Confusion Matrix)')
        plt.show()

    def predict_new_data(self, input_data):
        """
        Demo sırasında dışarıdan gelen tek bir veri için tahmin yapar.
        input_data: Sözlük (Dict) formatında olmalı. Örn: {'thetao': 22, 'o2': 200...}
        """
        if self.model is None:
            # Model yüklü değilse diskten yükle
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                self.le = joblib.load(os.path.join(self.model_dir, "label_encoder.pkl"))
            else:
                print("❌ Model dosyası bulunamadı! Önce eğitim yapın.")
                return None

        # Gelen veriyi DataFrame'e çevir 
        # Gerçek uygulamada sütun sırasını garantiye almak gerekir.
        df_new = pd.DataFrame([input_data])
        
        prediction_idx = self.model.predict(df_new)[0]
        prediction_label = self.le.inverse_transform([prediction_idx])[0]
        
        # Güven oranı (Olasılık)
        probs = self.model.predict_proba(df_new)[0]
        confidence = probs[prediction_idx] * 100
        
        return prediction_label, confidence
        

if __name__ == "__main__":
    predictor = FishPredictor()
    predictor.train_model()
