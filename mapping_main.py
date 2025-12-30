# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 09:09:17 2025

@author: XS
"""


import glob
import os
from osgeo import gdal
import numpy as np
import pandas as pd
import joblib

######TIFF---features
folder_path =  r'E:\Thesis\CO2_downscale\sample\mapping'
result_dir =   r'E:\Thesis\CO2_downscale\sample\predict'
model_path = r'E:\Thesis\CO2_downscale\sample\full_model.pkl'  

tif_files = glob.glob(os.path.join(folder_path, "*.tif"))
tif_files.sort() 

df = pd.DataFrame()      
for file_path in tif_files:
    
    col_name = os.path.splitext(os.path.basename(file_path))[0]
    col_name = col_name[:-2]    
    
    ds1 = gdal.Open(file_path)
    band1 = ds1.GetRasterBand(1)
    
    data1 = band1.ReadAsArray()
    
    shape = data1.shape  
 
    rows, cols = data1.shape

    data_new1 = data1.flatten()
        
    df[col_name] = data_new1

X = df.fillna(df.mean())
    
# ==================== load model ====================
print("\nload model...")

# 加载模型数据
model_data = joblib.load(model_path)
model = model_data['model']
feature_names = model_data['feature_names']
target_column = model_data['target_column']
best_params = model_data['best_params']

print(f"target: {target_column}")
print(f"feature: {len(feature_names)}")
print(f"params: {best_params}")
print(f"date: {model_data['training_date']}")
print(f"samples: {model_data['sample_count']}")

# ==================== predict ====================
print("\npredict...")

predictions = model.predict(X)
d = np.array(predictions) 
dnew = d.reshape(rows, cols)
            
####save csv
txtfile = os.path.join(result_dir, 'prediction.csv') 
          
np.savetxt(txtfile, dnew, delimiter=',')
print('save mapping' )


