import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

# ====================================
# LOAD AIS DATASET
# ====================================

df = pd.read_csv(
    "dataset/maritime_navigation_dataset.csv"
)

features = [
    "depth",
    "roll",
    "pitch",
    "yaw",
    "u",
    "v",
    "w",
    "p",
    "q",
    "r",
    "rudder",
    "stern_plane",
    "rpm",
    "ins_x",
    "ins_y",
    "current_x",
    "current_y",
    "ax",
    "ay",
    "az"
]

df = df[features]

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(df)

joblib.dump(
    scaler,
    "scaler.save"
)

import numpy as np

np.save(
    "scaled_data.npy",
    scaled_data
)

print("Dataset Prepared")
print(df.head())
# # Path to OXTS data folder
# folder_path = r"E:.\dataset\nari_dynamic.csv"

# data = []

# files = sorted(os.listdir(folder_path))

# for file in files:

#     file_path = os.path.join(folder_path, file)

#     with open(file_path, 'r') as f:

#         values = f.readline().split()

#         lat = float(values[0])
#         lon = float(values[1])
#         yaw = float(values[5])

#         vf = float(values[8])

#         ax = float(values[11])
#         ay = float(values[12])
#         az = float(values[13])

#         data.append([lat, lon, yaw, vf, ax, ay, az])

# df = pd.DataFrame(data,
#                   columns=[
#                       'lat',
#                       'lon',
#                       'yaw',
#                       'vf',
#                       'ax',
#                       'ay',
#                       'az'
#                   ])

# df.to_csv("trajectory_data.csv", index=False)

# print(df.head())