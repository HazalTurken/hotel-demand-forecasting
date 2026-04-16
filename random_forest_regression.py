import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# 🔹 Veriyi yükle
print("Veri yükleniyor...")
df = pd.read_csv("C:/Users/hazal/OneDrive/Masaüstü/hotel_bookings.csv")

# 🔹 Veri setini küçült
print("Veri seti küçültülüyor...")
df = df.sample(frac=0.3, random_state=42)

# 🔹 Aykırı değerleri temizle
def remove_outliers(df, columns):
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    return df

# 🔹 Sayısal özellikleri seç ve yeni özellikler oluştur
print("Özellikler oluşturuluyor...")
num_features = [
    'lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights',
    'adults', 'children', 'babies', 'adr', 'total_of_special_requests',
    'required_car_parking_spaces', 'booking_changes'
]

# Yeni özellikler oluştur
df['total_guests'] = df['adults'] + df['children'] + df['babies']
df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
df['avg_daily_rate'] = df['adr'] / df['total_nights'].replace(0, 1)
df['booking_lead_time_ratio'] = df['lead_time'] / (df['total_nights'].replace(0, 1) * 30)
df['special_requests_per_guest'] = df['total_of_special_requests'] / df['total_guests'].replace(0, 1)
df['booking_changes_per_night'] = df['booking_changes'] / df['total_nights'].replace(0, 1)

# Aykırı değerleri temizle
features_for_outliers = ['avg_daily_rate', 'booking_lead_time_ratio', 'special_requests_per_guest']
df = remove_outliers(df, features_for_outliers)

# Hedef değişkeni oluştur (sürekli değerler)
base_score = (
    (df['total_of_special_requests'] * 0.35) +
    (df['booking_changes'] * 0.25) +
    (df['total_guests'] * 0.15) +
    (df['avg_daily_rate'] * 0.15) +
    (df['booking_lead_time_ratio'] * 0.1)
)

# Gürültü ekle ve normalize et
np.random.seed(42)
noise = np.random.normal(0, 0.5, len(df))
base_score = base_score + noise

# Z-score normalizasyonu uygula
base_score = (base_score - base_score.mean()) / base_score.std()
df['review_score_continuous'] = (base_score * 2) + 5  # 0-10 aralığına ölçekle

# Kategorik değişkenleri dönüştür
print("Kategorik değişkenler dönüştürülüyor...")
cat_cols = [
    'hotel', 'meal', 'market_segment', 'distribution_channel',
    'reserved_room_type', 'deposit_type', 'customer_type'
]

for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown')
        df[col] = LabelEncoder().fit_transform(df[col])

# Özellikleri seç
all_features = num_features + [
    'total_guests', 'total_nights', 'avg_daily_rate', 
    'booking_lead_time_ratio', 'special_requests_per_guest',
    'booking_changes_per_night'
] + cat_cols

X = df[all_features].fillna(0)
y = df['review_score_continuous']

# Eğitim/test ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Veri ön işleme
print("Veri ön işleme yapılıyor...")
imputer = SimpleImputer(strategy='median')
scaler = RobustScaler()

X_train_processed = scaler.fit_transform(imputer.fit_transform(X_train))
X_test_processed = scaler.transform(imputer.transform(X_test))

# Random Forest modelini oluştur ve eğit
print("Model eğitiliyor...")
model = RandomForestRegressor(
    n_estimators=1500,  # Daha fazla ağaç
    max_depth=15,  # Daha derin ağaçlar
    min_samples_split=4,  # Daha düşük bölünme eşiği
    min_samples_leaf=2,  # Daha düşük yaprak eşiği
    max_features='log2',  # Logaritmik özellik seçimi
    max_leaf_nodes=100,  # Maksimum yaprak sayısı
    min_impurity_decrease=0.0001,  # Minimum saflık azalması
    bootstrap=True,  # Bootstrap örnekleme
    oob_score=True,  # Out-of-bag skor hesaplama
    warm_start=True,  # Sıcak başlangıç
    random_state=42,
    n_jobs=-1,  # Tüm CPU çekirdeklerini kullan
    ccp_alpha=0.01  # Cost-complexity pruning
)

# Özellik önemliliği için özel bir fonksiyon
def calculate_feature_importance(model, X, y, n_iterations=10):
    importances = np.zeros((n_iterations, X.shape[1]))
    for i in range(n_iterations):
        # Her iterasyonda farklı bir random state ile model eğit
        model.set_params(random_state=42 + i)
        model.fit(X, y)
        importances[i] = model.feature_importances_
    return np.mean(importances, axis=0)

# Modeli eğit
model.fit(X_train_processed, y_train)

# Özellik önemliliğini hesapla
feature_importances = calculate_feature_importance(model, X_train_processed, y_train)

# Tahminleri yap
y_pred = model.predict(X_test_processed)

# Sürekli tahminleri sınıflara ayır
def score_to_class(score):
    if score < 4:
        return 1
    elif score < 6:
        return 5
    else:
        return 9

y_test_class = np.array([score_to_class(score) for score in y_test])
y_pred_class = np.array([score_to_class(score) for score in y_pred])

# Performans Metrikleri
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
acc = accuracy_score(y_test_class, y_pred_class)

print("\n--- Performans ---")
print(f"Accuracy: {acc:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

print("\n--- Sınıflandırma Raporu ---")
print(classification_report(y_test_class, y_pred_class))

# Grafikler
print("Grafikler oluşturuluyor...")

# 1. Korelasyon Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df[all_features + ['review_score_continuous']].corr(), cmap='coolwarm', annot=True, fmt='.2f')
plt.title("Korelasyon Heatmap", fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap_rf.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Gerçek vs Tahmini (Sürekli Değerler)
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred, alpha=0.5, c='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Gerçek Değerler", fontsize=12)
plt.ylabel("Tahmini Değerler", fontsize=12)
plt.title("Gerçek vs Tahmini Review Skorları (Sürekli)", fontsize=16, pad=20)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('actual_vs_predicted_rf.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Q-Q Plot (Sürekli Değerler)
plt.figure(figsize=(10, 8))
stats.probplot(y_test - y_pred, dist="norm", plot=plt)
plt.title("Q-Q Plot (Hata Dağılımı)", fontsize=16, pad=20)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('qq_plot_rf.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Hata Dağılımı (Sürekli Değerler)
plt.figure(figsize=(10, 8))
sns.histplot(y_test - y_pred, kde=True, color='purple')
plt.title("Hata Dağılımı", fontsize=16, pad=20)
plt.xlabel("Hata (Gerçek - Tahmin)", fontsize=12)
plt.ylabel("Frekans", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('error_distribution_rf.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. En Önemli Özellikler
plt.figure(figsize=(12, 8))
importance = pd.Series(feature_importances, index=X.columns).sort_values(ascending=False).head(15)
importance.plot(kind='barh', color='skyblue')
plt.title("Modelde En Önemli 15 Özellik (Ortalama)", fontsize=16, pad=20)
plt.xlabel("Önem Skoru", fontsize=12)
plt.ylabel("Özellikler", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('feature_importance_rf.png', dpi=300, bbox_inches='tight')
plt.close()

print("İşlem tamamlandı!") 