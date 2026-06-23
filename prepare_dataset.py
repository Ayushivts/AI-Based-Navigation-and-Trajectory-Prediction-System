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

print(df["yaw"].min())
print(df["yaw"].max())

features = [
    "x",
    "y",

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

    "speed",

    "ins_x",
    "ins_y",

    "ins_heading",
    "ins_depth",

    "current_x",
    "current_y",

    "current_speed",
    "current_direction",

    "ax",
    "ay",
    "az",

    "ins_error",

    "sonar_detected",
    "obstacle_distance",
    "obstacle_radius",
    "obstacle_bearing",
    "sonar_confidence"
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
