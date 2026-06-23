import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split

# =====================================
# LOAD DATA
# =====================================

print("Loading dataset...")

X = np.load("X.npy", mmap_mode="r")
Y = np.load("Y.npy", mmap_mode="r")

print("X Shape:", X.shape)
print("Y Shape:", Y.shape)

# =====================================
# TRAIN TEST SPLIT
# =====================================

indices = np.arange(len(X))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42
)

# =====================================
# CUSTOM DATASET
# =====================================

class NavigationDataset(Dataset):

    def __init__(self, X, Y, indices):
        self.X = X
        self.Y = Y
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        real_idx = self.indices[idx]

        x = torch.tensor(
            self.X[real_idx],
            dtype=torch.float32
        )

        y = torch.tensor(
            self.Y[real_idx],
            dtype=torch.float32
        )

        return x, y


train_dataset = NavigationDataset(
    X,
    Y,
    train_idx
)

test_dataset = NavigationDataset(
    X,
    Y,
    test_idx
)

# =====================================
# DATALOADERS
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

# =====================================
# MODEL
# =====================================

class LSTMModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=30,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            1200
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        out = out.view(
            -1,
            600,
            2
        )

        return out


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)

model = LSTMModel().to(device)

# =====================================
# LOSS + OPTIMIZER
# =====================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# =====================================
# TRAINING
# =====================================

EPOCHS = 20

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for batch_X, batch_Y in train_loader:

        batch_X = batch_X.to(device)
        batch_Y = batch_Y.to(device)

        pred = model(batch_X)

        loss = criterion(
            pred,
            batch_Y
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = (
        running_loss /
        len(train_loader)
    )

    # ====================
    # VALIDATION
    # ====================

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for batch_X, batch_Y in test_loader:

            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)

            pred = model(batch_X)

            loss = criterion(
                pred,
                batch_Y
            )

            val_loss += loss.item()

    val_loss = (
        val_loss /
        len(test_loader)
    )

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )

# =====================================
# SAVE MODEL
# =====================================

torch.save(
    model.state_dict(),
    "navigation_model.pth"
)

print("\nModel Saved Successfully!")