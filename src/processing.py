import os
import pickle
import numpy as np
import pandas as pd

# 1. ĐỌC DỮ LIỆU & SẮP XẾP THEO THỜI GIAN
df = pd.read_csv("data/raw/air_quality_hcm_raw.csv")
# Chuyển cột datetime sang kiểu thời gian chuẩn, sắp xếp tăng dần và xóa trùng lặp
df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
df = df.sort_values("datetime").drop_duplicates().reset_index(drop=True)

# 2. XỬ LÝ DỮ LIỆU THIẾU
# bfill/ffill nếu biên bị NaN
cols_with_na = ["o3", "pm2_5", "pm10"]
for col in cols_with_na:
    df[col] = df[col].bfill().ffill()

# 3. TÍNH CHỈ SỐ AQI VÀ GÁN NHÃN (VN-AQI)
def calc_sub_aqi(cp, breakpoints):
    if pd.isna(cp):
        return np.nan
    cp = max(0, cp)
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= cp <= c_high:
            return ((i_high - i_low) / (c_high - c_low)) * (cp - c_low) + i_low
    return 500.0

bp_pm25 = [(0, 25, 0, 50), (25, 50, 51, 100), (50, 80, 101, 150),
           (80, 150, 151, 200), (150, 250, 201, 300), (250, 500, 301, 500)]
bp_pm10 = [(0, 50, 0, 50), (50, 150, 51, 100), (150, 250, 101, 150),
           (250, 350, 151, 200), (350, 420, 201, 300), (420, 600, 301, 500)]
bp_so2 = [(0, 125, 0, 50), (125, 350, 51, 100), (350, 550, 101, 150),
          (550, 800, 151, 200), (800, 1600, 201, 300), (1600, 2620, 301, 500)]
bp_no2 = [(0, 100, 0, 50), (100, 200, 51, 100), (200, 700, 101, 150),
          (700, 1200, 151, 200), (1200, 2350, 201, 300), (2350, 3850, 301, 500)]
bp_o3 = [(0, 160, 0, 50), (160, 200, 51, 100), (200, 300, 101, 150),
         (300, 400, 151, 200), (400, 800, 201, 300), (800, 1200, 301, 500)]
bp_co = [(0, 10000, 0, 50), (10000, 30000, 51, 100), (30000, 45000, 101, 150),
         (45000, 60000, 151, 200), (60000, 90000, 201, 300), (90000, 150000, 301, 500)]

aqi_pm25 = df["pm2_5"].apply(lambda x: calc_sub_aqi(x, bp_pm25))
aqi_pm10 = df["pm10"].apply(lambda x: calc_sub_aqi(x, bp_pm10))
aqi_so2 = df["so2"].apply(lambda x: calc_sub_aqi(x, bp_so2))
aqi_no2 = df["no2"].apply(lambda x: calc_sub_aqi(x, bp_no2))
aqi_o3 = df["o3"].apply(lambda x: calc_sub_aqi(x, bp_o3))
aqi_co = df["co"].apply(lambda x: calc_sub_aqi(x, bp_co))
# Lấy chỉ số AQI phụ lớn nhất
df["aqi"] = np.round(np.maximum.reduce([aqi_pm25, aqi_pm10, aqi_so2, aqi_no2, aqi_o3, aqi_co])).astype(int)

def aqi_to_category(aqi):
    if aqi <= 50: return "Tốt"
    elif aqi <= 100: return "Trung bình"
    elif aqi <= 150: return "Kém"
    elif aqi <= 200: return "Xấu"
    elif aqi <= 300: return "Rất xấu"
    else: return "Nguy hại"

df["category"] = df["aqi"].apply(aqi_to_category)

df.to_csv("data/hcmc_aqi_labeled.csv", index=False)

# 4. CHIA TẬP TRAIN / VAL / TEST (70% / 15% / 15%)
def stratified_split(dataframe, target_col, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for _, group in dataframe.groupby(target_col):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train:n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])      
    return (
        dataframe.loc[train_idx].reset_index(drop=True),
        dataframe.loc[val_idx].reset_index(drop=True),
        dataframe.loc[test_idx].reset_index(drop=True),
    )
train_df, val_df, test_df = stratified_split(df, "category")

# Xuất ra các file CSV chưa chuẩn hóa
train_df.to_csv("data/unscaled/train.csv", index=False)
val_df.to_csv("data/unscaled/val.csv", index=False)
test_df.to_csv("data/unscaled/test.csv", index=False)

# 5. CHUẨN HÓA MIN-MAX
feature_cols = [
    "co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3",
    "temperature_C", "humidity_%", "rain_mm", "wind_speed_kmh"
]
scaler_params = {}
for col in feature_cols:
    c_min = float(train_df[col].min())
    c_max = float(train_df[col].max())
    scaler_params[col] = {"min": c_min, "max": c_max}
    denom = c_max - c_min if c_max != c_min else 1.0
    train_df[col] = (train_df[col] - c_min) / denom
    val_df[col]   = (val_df[col] - c_min) / denom
    test_df[col]  = (test_df[col] - c_min) / denom

# Xuất ra các file CSV đã chuẩn hóa và file scaler_params.pkl
train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/val.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

with open("saved_models/scaler_params.pkl", "wb") as f:
    pickle.dump(scaler_params, f)

print("Hoàn tất tiền xử lý")
print(f"Train: {train_df.shape} | Val: {val_df.shape} | Test: {test_df.shape}")