import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Veriyi Yükle (JSON Lines formatı için lines=True)
print("Veri yükleniyor... Lütfen bekleyin.")
df = pd.read_json('News_Category_Dataset_v3.json', lines=True)

# 2. Gereksiz sütunları atalım ve metinleri birleştirelim
# Haber başlığı (headline) ve kısa açıklamayı (short_description) birleştirerek daha güçlü bir metin elde edelim
df['full_text'] = df['headline'] + " " + df['short_description']

# Sadece en çok habere sahip ilk 10 kategoriyi seçelim (Modelin daha doğru çalışması için)
top_10_categories = df['category'].value_counts().nlargest(10).index
df = df[df['category'].isin(top_10_categories)]

print(f"Eğitim için seçilen kategoriler: {list(top_10_categories)}")

# 3. Veriyi Böl (Eğitim ve Test)
X_train, X_test, y_train, y_test = train_test_split(
    df['full_text'], df['category'], test_size=0.2, random_state=42
)

# 4. Metni Sayısallaştır (TF-IDF)
print("Metinler analiz ediliyor (TF-IDF)...")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Modeli Eğit (Random Forest)
print("Model eğitiliyor... Bu işlem bir kaç dakika sürebilir.")
model = RandomForestClassifier(n_estimators=100, n_jobs=-1)
model.fit(X_train_tfidf, y_train)

# 6. Başarı Skorunu Gör
score = model.score(X_test_tfidf, y_test)
print(f"Model Başarı Skoru: %{score*100:.2f}")

# 7. Modelleri Kaydet (Uygulamada kullanmak için)
joblib.dump(model, 'haber_modeli.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Model ve Vectorizer başarıyla kaydedildi!")