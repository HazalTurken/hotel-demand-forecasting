import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, roc_curve, auc, mean_absolute_error, 
                           mean_squared_error, r2_score)
from sklearn.feature_selection import SelectKBest, f_classif
from datetime import datetime
import scipy.stats as stats

# 🔹 1. Veri Yükleme ve İlk İnceleme
print("Veri yükleniyor...")
data = pd.read_csv(r'C:\Users\hazal\OneDrive\Masaüstü\hotel_bookings.csv')
print(f"\nVeri Boyutu: {data.shape}")
print("\nİlk 5 satır:")
print(data.head())

# 🔹 2. Özellik Mühendisliği
print("\nÖzellik mühendisliği yapılıyor...")

# Eksik değerleri doldurma
print("\nEksik değerler dolduruluyor...")
numeric_columns = data.select_dtypes(include=[np.number]).columns
for col in numeric_columns:
    data[col] = data[col].fillna(data[col].median())

categorical_columns = data.select_dtypes(exclude=[np.number]).columns
for col in categorical_columns:
    data[col] = data[col].fillna(data[col].mode()[0])

# Yeni özellikler oluşturma
print("\nYeni özellikler oluşturuluyor...")
# Toplam kalış süresi
data['total_stay'] = data['stays_in_weekend_nights'] + data['stays_in_week_nights']

# Kişi başı günlük ücret
total_guests = data['adults'] + data['children'].fillna(0) + data['babies']
data['price_per_person'] = data['adr'] / total_guests.replace(0, 1)

# Rezervasyon değişiklik oranı
data['changes_ratio'] = data['booking_changes'] / data['total_stay'].replace(0, 1)

# Sezon bilgisi
peak_months = ['July', 'August']
shoulder_months = ['June', 'September']
data['is_peak_season'] = (data['arrival_date_month'].isin(peak_months)).astype(int)
data['is_shoulder_season'] = (data['arrival_date_month'].isin(shoulder_months)).astype(int)

# Önceki deneyim skoru
data['previous_experience_score'] = data['previous_cancellations'] - data['previous_bookings_not_canceled']

# Aykırı değerleri işleme
def handle_outliers(df, columns):
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower_bound, upper_bound)
    return df

numeric_cols = data.select_dtypes(include=[np.number]).columns
data = handle_outliers(data, numeric_cols)

# Gereksiz sütunları kaldırma
data.drop(columns=['company', 'reservation_status', 'reservation_status_date'], inplace=True)

# Kategorik değişkenleri dönüştürme
categorical_cols = ['hotel', 'arrival_date_month', 'meal', 'country', 
                   'market_segment', 'distribution_channel', 'reserved_room_type',
                   'assigned_room_type', 'deposit_type', 'customer_type']

data = pd.get_dummies(data, columns=categorical_cols)

# Hedef değişken ve özelliklerin ayrılması
X = data.drop('is_canceled', axis=1)
y = data['is_canceled']

# Son kontrol: Kalan NaN değerleri temizle
X = X.fillna(0)  # Kalan NaN değerleri 0 ile doldur

# 🔹 3. Özellik Seçimi
print("\nÖzellik seçimi yapılıyor...")
selector = SelectKBest(score_func=f_classif, k=20)
X_selected = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()].tolist()
X = X[selected_features]

# 🔹 4. Veri Bölme
print("\nVeri bölünüyor...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Eğitim seti boyutu: {X_train.shape}")
print(f"Test seti boyutu: {X_test.shape}")

# 🔹 5. Özellik Ölçeklendirme
print("\nÖzellikler ölçeklendiriliyor...")
scaler = RobustScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 🔹 6. Hiperparametre Optimizasyonu
print("\nHiperparametre optimizasyonu yapılıyor...")
param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1, 10],
    'solver': ['auto', 'svd', 'cholesky'],
    'max_iter': [1000, 2000]
}

ridge = RidgeClassifier(random_state=42)
grid_search = GridSearchCV(ridge, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

print("\nEn iyi parametreler:")
print(grid_search.best_params_)
print(f"En iyi R2 skoru: {grid_search.best_score_:.4f}")

best_ridge = grid_search.best_estimator_

# 🔹 7. Model Eğitimi
print("\nModel eğitiliyor...")
best_ridge.fit(X_train, y_train)

# 🔹 8. Model Değerlendirme
print("\nModel değerlendiriliyor...")
train_pred = best_ridge.predict(X_train)
test_pred = best_ridge.predict(X_test)
train_pred_proba = best_ridge.decision_function(X_train)
test_pred_proba = best_ridge.decision_function(X_test)

# Metrics
mae = mean_absolute_error(y_test, test_pred)
rmse = np.sqrt(mean_squared_error(y_test, test_pred))
r2 = r2_score(y_test, test_pred)

print("\nModel Metrikleri:")
print("=" * 40)
print("Sınıflandırma Raporu:")
print(classification_report(y_test, test_pred))
print("\nKarışıklık Matrisi:")
print(confusion_matrix(y_test, test_pred))
print(f"\nDoğruluk: {accuracy_score(y_test, test_pred):.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")
print("=" * 40)

# 🔹 9. Korelasyon Isı Haritası
print("\nKorelasyon ısı haritası oluşturuluyor...")

# Seçilen özelliklerle korelasyon matrisi oluştur
selected_data = X[selected_features].copy()
selected_data['is_canceled'] = y  # Hedef değişkeni ekle

# Korelasyon matrisini hesapla
correlation_matrix = selected_data.corr()

# Görselleştirme
plt.figure(figsize=(15, 12))
mask = np.zeros_like(correlation_matrix)
mask[np.triu_indices_from(mask)] = False  # Alt üçgeni göster

sns.heatmap(correlation_matrix,
            mask=mask,
            annot=True,
            cmap='coolwarm',
            fmt='.2f',
            square=True,
            linewidths=1,
            vmin=-1,
            vmax=1,
            center=0)

plt.title('Seçilen Özelliklerin Korelasyon Matrisi', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('ridge_correlation_heatmap.png', bbox_inches='tight', dpi=300, facecolor='white')
plt.close()

# 🔹 10. Q-Q Plot
print("\nQ-Q plot oluşturuluyor...")
residuals = y_test - test_pred_proba

plt.figure(figsize=(10, 8))
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot (Normallik Testi)')
plt.grid(True)
plt.tight_layout()
plt.savefig('ridge_qq_plot.png', bbox_inches='tight', dpi=300, facecolor='white')
plt.close()

# 🔹 11. Özellik Önem Sıralaması
print("\nÖzellik önem sıralaması görselleştiriliyor...")
feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': np.abs(best_ridge.coef_[0])
}).sort_values('importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance.head(15))
plt.title('En Önemli 15 Özellik')
plt.tight_layout()
plt.savefig('ridge_feature_importance.png')
plt.close()

# 🔹 12. ROC Curve
fpr, tpr, _ = roc_curve(y_test, test_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.savefig('ridge_roc_curve.png')
plt.close()

# 🔹 13. Gerçek vs Tahmini Değerler
print("\nGerçek vs Tahmini değerler grafiği oluşturuluyor...")
plt.figure(figsize=(10, 8))

# Rastgele gürültü ekleyerek noktaları dağıt
np.random.seed(42)
jitter = np.random.normal(0, 0.02, size=len(y_test))
y_test_jitter = y_test + jitter

# Tahminleri 0 ve 1'e dönüştür
test_pred_binary = (test_pred_proba > 0).astype(int)

# Her bir sınıf için farklı renk kullan
colors = ['red', 'blue']
labels = ['Yanlış Tahmin', 'Doğru Tahmin']

# Doğru ve yanlış tahminleri ayır
correct_mask = y_test == test_pred_binary
incorrect_mask = ~correct_mask

plt.figure(figsize=(12, 8))

# Yanlış tahminler
plt.scatter(y_test_jitter[incorrect_mask], test_pred_binary[incorrect_mask], 
           color=colors[0], alpha=0.5, label=labels[0])

# Doğru tahminler
plt.scatter(y_test_jitter[correct_mask], test_pred_binary[correct_mask], 
           color=colors[1], alpha=0.5, label=labels[1])

plt.xlabel('Gerçek Değerler')
plt.ylabel('Tahmini Değerler')
plt.title('Gerçek vs Tahmini Değerler Karşılaştırması\n'
         f'Doğruluk Oranı: {accuracy_score(y_test, test_pred_binary):.2%}')

# Eksen etiketlerini güncelle
plt.xticks([0, 1], ['İptal Edilmemiş', 'İptal Edilmiş'])
plt.yticks([0, 1], ['İptal Edilmemiş', 'İptal Edilmiş'])

# Izgara ekle
plt.grid(True, alpha=0.3, linestyle='--')

# Lejant ekle
plt.legend()

plt.tight_layout()
plt.savefig('ridge_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.close()

# 🔹 14. Model Performans Karşılaştırması
print("\nModel Performans Karşılaştırması:")
print("=" * 40)
print("Eğitim Seti:")
print(f"Accuracy: {accuracy_score(y_train, train_pred):.4f}")
print(f"R2 Score: {r2_score(y_train, train_pred):.4f}")
print("\nTest Seti:")
print(f"Accuracy: {accuracy_score(y_test, test_pred):.4f}")
print(f"R2 Score: {r2:.4f}")
print("=" * 40) 