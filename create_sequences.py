import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

# =========================
# LOAD DATASET
# =========================

data = np.load("scaled_data.npy")

data = data[::50]

print("Before:", np.load("scaled_data.npy").shape)
print("After :", data.shape)

# =========================
# NORMALIZE DATA
# =========================
INPUT_STEPS = 300
OUTPUT_STEPS = 600

X = []
Y = []

for i in range(
    len(data)
    - INPUT_STEPS
    - OUTPUT_STEPS
):

    X.append(
        data[
            i:i+INPUT_STEPS
        ]
    )

    Y.append(
        data[
            i+INPUT_STEPS:
            i+INPUT_STEPS+OUTPUT_STEPS,
            [0,1]
        ]
    )

X = np.array(X)
Y = np.array(Y)


np.save("X.npy", X)
np.save("Y.npy", Y)

print(X.shape)
print(Y.shape)

print("\nSequences Saved Successfully!")