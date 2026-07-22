import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

from sonar_obstacles import SonarSensor
from route_planning import replan_route
sonar = SonarSensor()


# =====================================
# LOAD DATA
# =====================================

X = np.load("X.npy")
Y = np.load("Y.npy")

print("X:", X.shape)
print("Y:", Y.shape)


# =====================================
# MODEL
# =====================================

class Attention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, outputs):

        weights = torch.softmax(
            self.attn(outputs),
            dim=1
        )

        context = torch.sum(
            weights * outputs,
            dim=1
        )

        return context


class BiLSTMAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=30,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(128)

        self.fc1 = nn.Linear(256,512)

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(512,1200)

    def forward(self,x):

        outputs,_ = self.lstm(x)

        context = self.attention(outputs)

        out = self.fc1(context)

        out = self.relu(out)

        out = self.dropout(out)

        out = self.fc2(out)

        out = out.view(-1,600,2)

        return out
# =====================================
# LOAD MODEL
# =====================================

model = BiLSTMAttention()

model.load_state_dict(
    torch.load(
        "navigation_model.pth",
        map_location="cpu"
    )
)

model.eval()


# =====================================
# SELECT TEST SAMPLE
# =====================================

sample = 100

input_sequence = torch.tensor(
    X[sample:sample+1],
    dtype=torch.float32
)

actual_route = Y[sample]


# =====================================
# PREDICT
# =====================================

with torch.no_grad():

    predicted_route = model(
        input_sequence
    )

predicted_route = predicted_route.numpy()[0]


# =====================================
# CREATE INS DRIFT
# =====================================

ins_route = actual_route.copy()

ins_route[:, 0] += np.linspace(
    0,
    0.05,
    len(ins_route)
)

ins_route[:, 1] += np.linspace(
    0,
    0.05,
    len(ins_route)
)


# =====================================
# SONAR DETECTION
# =====================================

sonar = SonarSensor()

safe_route = replan_route(
    predicted_route,
    sonar
)


# =====================================
# EVALUATION
# =====================================

ai_rmse = np.sqrt(
    mean_squared_error(
        actual_route,
        predicted_route
    )
)

ai_mae = mean_absolute_error(
    actual_route,
    predicted_route
)

ins_rmse = np.sqrt(
    mean_squared_error(
        actual_route,
        ins_route
    )
)

ins_mae = mean_absolute_error(
    actual_route,
    ins_route
)

print("\n========== RESULTS ==========")

print("AI RMSE :", ai_rmse)
print("AI MAE  :", ai_mae)

print("INS RMSE:", ins_rmse)
print("INS MAE :", ins_mae)


# =====================================
# PLOT
# =====================================

plt.figure(figsize=(10, 8))

plt.plot(
    actual_route[:, 0],
    actual_route[:, 1],
    linewidth=3,
    color="blue",
    label="Actual Route"
)

plt.plot(
    ins_route[:, 0],
    ins_route[:, 1],
    "--",
    linewidth=2,
    color="green",
    label="INS Route"
)

plt.plot(
    predicted_route[:, 0],
    predicted_route[:, 1],
    color="red",
    linewidth=2,
    label="Predicted Route"
)

plt.plot(
    safe_route[:, 0],
    safe_route[:, 1],
    color="orange",
    linewidth=3,
    label="Safe Route"
)

# =====================================
# MOVE OBSTACLES FOR VISUALIZATION
# =====================================

for _ in range(50):
    sonar.update_obstacles()

# =====================================
# DRAW OBSTACLES
# =====================================

for obs in sonar.obstacles:

    circle = plt.Circle(
        (obs["x"], obs["y"]),
        obs["radius"],
        color="saddlebrown",
        alpha=0.5
    )

    plt.gca().add_patch(circle)

    plt.text(
        obs["x"],
        obs["y"],
        obs["name"],
        ha="center",
        va="center",
        fontsize=10,
        color="white",
        weight="bold"
    )

    if "vx" in obs and "vy" in obs:

        plt.arrow(
            obs["x"],
            obs["y"],
            obs["vx"] * 300,
            obs["vy"] * 300,
            color="black",
            width=0.0003,
            head_width=0.006,
            length_includes_head=True
        )

        # Future position
        future_x, future_y = sonar.predict_position(obs, 30)

        plt.scatter(
            future_x,
            future_y,
            marker="x",
            s=80,
            color="red"
        )

        future_circle = plt.Circle(
            (future_x, future_y),
            obs["radius"],
            fill=False,
            linestyle="--",
            color="red",
            linewidth=1.5
        )

        plt.gca().add_patch(future_circle)

        plt.scatter(
            actual_route[0,0],
            actual_route[0,1],
            color="green",
            marker="o",
            s=120,
            label="Start"
        )

        plt.scatter(
            actual_route[-1,0],
            actual_route[-1,1],
            color="purple",
            marker="*",
            s=220,
            label="Destination"
        )

        difference = np.linalg.norm(
            safe_route - predicted_route,
            axis=1
        )

        indices = np.where(difference > 0.01)[0]

        plt.scatter(
            safe_route[indices,0],
            safe_route[indices,1],
            color="red",
            s=30,
            label="Avoidance Point"
        )


plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "GPS-Denied Maritime Navigation with Sonar Avoidance"
)

plt.legend()

plt.grid(True)


np.save(
    "actual_route.npy",
    actual_route
)

np.save(
    "predicted_route.npy",
    predicted_route
)

np.save(
    "safe_route.npy",
    safe_route
)
np.save(
    "obstacles.npy",
    sonar.obstacles
)

plt.savefig(
    "navigation_result.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()