# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestRegressor
# import joblib
# import os

# BASE = os.path.dirname(os.path.abspath(__file__))
# df = pd.read_csv(os.path.join(BASE, "crop_data.csv"))

# df['crop'] = df['crop'].str.lower()
# df['soil'] = df['soil'].str.lower()
# df['season'] = df['season'].str.lower()
# df['irrigation'] = df['irrigation'].str.lower()

# enc_crop = LabelEncoder()
# enc_soil = LabelEncoder()
# enc_season = LabelEncoder()
# enc_irrigation = LabelEncoder()

# df['crop_enc'] = enc_crop.fit_transform(df['crop'])
# df['soil_enc'] = enc_soil.fit_transform(df['soil'])
# df['season_enc'] = enc_season.fit_transform(df['season'])
# df['irrigation_enc'] = enc_irrigation.fit_transform(df['irrigation'])

# X = df[['crop_enc', 'soil_enc', 'season_enc', 'irrigation_enc']]
# y1 = df['growth_days']
# y2 = df['irrigation_gap_days']
# y3 = df['fertilizer_times']

# model_growth = RandomForestRegressor().fit(X, y1)
# model_irrigation = RandomForestRegressor().fit(X, y2)
# model_fertilizer = RandomForestRegressor().fit(X, y3)

# joblib.dump(model_growth, "model_growth.pkl")
# joblib.dump(model_irrigation, "model_irrigation.pkl")
# joblib.dump(model_fertilizer, "model_fertilizer.pkl")

# joblib.dump(enc_crop, "enc_crop.pkl")
# joblib.dump(enc_soil, "enc_soil.pkl")
# joblib.dump(enc_season, "enc_season.pkl")
# joblib.dump(enc_irrigation, "enc_irrigation.pkl")

# print("Model training completed successfully!")






import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import joblib
import os

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "crop_data.csv"))

df['crop'] = df['crop'].str.lower()
df['soil'] = df['soil'].str.lower()
df['season'] = df['season'].str.lower()
df['irrigation'] = df['irrigation'].str.lower()

enc_crop = LabelEncoder()
enc_soil = LabelEncoder()
enc_season = LabelEncoder()
enc_irrigation = LabelEncoder()

df['crop_enc'] = enc_crop.fit_transform(df['crop'])
df['soil_enc'] = enc_soil.fit_transform(df['soil'])
df['season_enc'] = enc_season.fit_transform(df['season'])
df['irrigation_enc'] = enc_irrigation.fit_transform(df['irrigation'])

X = df[['crop_enc', 'soil_enc', 'season_enc', 'irrigation_enc']]
y1 = df['growth_days']
y2 = df['irrigation_gap_days']
y3 = df['fertilizer_times']

# Split dataset
X_train, X_test, y1_train, y1_test = train_test_split(X, y1, test_size=0.2, random_state=42)
_, _, y2_train, y2_test = train_test_split(X, y2, test_size=0.2, random_state=42)
_, _, y3_train, y3_test = train_test_split(X, y3, test_size=0.2, random_state=42)

# Train models
model_growth = RandomForestRegressor().fit(X_train, y1_train)
model_irrigation = RandomForestRegressor().fit(X_train, y2_train)
model_fertilizer = RandomForestRegressor().fit(X_train, y3_train)


# ---------------------------------------------------
# 🔥 FUNCTION TO PRINT ACCURACY IN PERCENTAGE FORMAT
# ---------------------------------------------------
def print_metrics(name, model, X_train, y_train, X_test, y_test):
    print(f"\n===== Accuracy Report → {name} =====")

    # Training Accuracy (R²)
    train_r2 = r2_score(y_train, model.predict(X_train)) * 100
    print("Training Accuracy (R²):", f"{train_r2:.2f}%")

    # Testing Accuracy (R²)
    test_r2 = r2_score(y_test, model.predict(X_test)) * 100
    print("Testing Accuracy (R²):", f"{test_r2:.2f}%")

    # Error metrics
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))

    print("=====================================")



# Print accuracy for all 3 models
print_metrics("GROWTH DAYS MODEL", model_growth, X_train, y1_train, X_test, y1_test)
print_metrics("IRRIGATION GAP MODEL", model_irrigation, X_train, y2_train, X_test, y2_test)
print_metrics("FERTILIZER TIMES MODEL", model_fertilizer, X_train, y3_train, X_test, y3_test)



# Save Models
joblib.dump(model_growth, "model_growth.pkl")
joblib.dump(model_irrigation, "model_irrigation.pkl")
joblib.dump(model_fertilizer, "model_fertilizer.pkl")

# Save Encoders
joblib.dump(enc_crop, "enc_crop.pkl")
joblib.dump(enc_soil, "enc_soil.pkl")
joblib.dump(enc_season, "enc_season.pkl")
joblib.dump(enc_irrigation, "enc_irrigation.pkl")

print("\nModel training completed successfully!")
