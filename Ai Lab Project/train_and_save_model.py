import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os


DATA_PATH = "restaurant.csv"
MODEL_DIR = "model_files"
os.makedirs(MODEL_DIR, exist_ok=True)


df = pd.read_csv(DATA_PATH)

df = df.fillna(df.mode().iloc[0])

X = df.iloc[:, :-1].copy()
y = df.iloc[:, -1].copy()

cat_cols = X.select_dtypes(include=['object']).columns.tolist()
encoders = {}


for col in cat_cols:
  le = LabelEncoder()
X[col] = le.fit_transform(X[col].astype(str))
encoders[col] = le

if y.dtype == 'object':
 try:
  y = pd.to_numeric(y)
 except:
  y = LabelEncoder().fit_transform(y.astype(str))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, os.path.join(MODEL_DIR, 'model.joblib'))
joblib.dump({'encoders': encoders, 'feature_cols': X.columns.tolist()}, os.path.join(MODEL_DIR, 'encoders.joblib'))


print('Saved model and encoders to', MODEL_DIR)