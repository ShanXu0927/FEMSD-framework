# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 09:09:17 2025

@author: XS
"""

import glob
import os
from osgeo import gdal
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from datetime import datetime
import json
import joblib

######TIFF---features
folder_path =  r'E:\Thesis\CO2_downscale\sample\model'
result_dir =   r'E:\Thesis\CO2_downscale\sample'


tif_files = glob.glob(os.path.join(folder_path, "*.tif"))
tif_files.sort() 

df = pd.DataFrame()       
for file_path in tif_files:
    
    col_name = os.path.splitext(os.path.basename(file_path))[0]
        
    ds1 = gdal.Open(file_path)
    band1 = ds1.GetRasterBand(1)
    
    data1 = band1.ReadAsArray()
    
    data_new1 = data1.flatten()
        
    
    df[col_name] = data_new1

target_keyword='EDG'
target_cols = [col for col in df.columns if target_keyword.upper() in col.upper()]
y = df[target_cols[0]]
X = df.drop(columns=target_cols)


X = X.fillna(X.mean())
y = y.fillna(y.mean())
    

X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
    }
    

rf = RandomForestRegressor(random_state=42, n_jobs=1)
grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='r2', n_jobs=1, verbose=1
    )
    
print("select params...")
grid_search.fit(X_train, y_train)


best_params = grid_search.best_params_
best_score = grid_search.best_score_
best_model_tuned = grid_search.best_estimator_

print(f"best_params: {grid_search.best_params_}")
print(f"best R²: {grid_search.best_score_:.4f}")


params_to_save = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'target_column': target_cols,
    'feature_count': X.shape[1],
    'sample_count': len(X),
    'best_params': best_params,
    'best_cv_score': float(best_score)
}

params_file = os.path.join(result_dir, "best_parameters.json")
with open(params_file, 'w') as f:
    json.dump(params_to_save, f, indent=4)

    

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
    
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
    
print(f"test R²: {r2:.4f}")
print(f"test MSE: {mse:.4f}")


# ==================== all samples model ====================
print("\nbest_params for all samples...")


full_model = RandomForestRegressor(
    **best_params,
    random_state=42,
    n_jobs=1
)

full_model.fit(X, y)

print(f"finish，use {len(X)} samples")

# ==================== save model ====================
print("\nsave model...")

model_data = {
    'model': full_model,
    'feature_names': X.columns.tolist(),
    'target_column': target_cols,
    'best_params': best_params,
    'training_date': datetime.now().strftime('%Y-%m-%d'),
    'sample_count': len(X),
}

model_file = os.path.join(result_dir, "full_model.pkl")
joblib.dump(model_data, model_file)

print(f"model saved: {model_file}")
   