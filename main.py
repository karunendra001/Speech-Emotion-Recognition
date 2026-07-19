import os
import pandas as pd

DATASET_PATH = "dataset"

emotion_map = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

audio_paths = []
emotions = []

for actor in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in sorted(os.listdir(actor_path)):

        if file.endswith(".wav"):

            emotion_code = file.split("-")[2]

            if emotion_code in emotion_map:

                audio_paths.append(
                    os.path.join(actor_path, file)
                )

                emotions.append(
                    emotion_map[emotion_code]
                )

df = pd.DataFrame({
    "Path": audio_paths,
    "Emotion": emotions
})

print(df.head())

print("\nTotal Audio Files :", len(df))

print("\nEmotion Distribution\n")

print(df["Emotion"].value_counts())

import librosa
import numpy as np

N_MFCC = 40
MAX_LEN = 173

def extract_features(file_path):

    signal, sample_rate = librosa.load(
        file_path,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=N_MFCC
    )

    if mfcc.shape[1] < MAX_LEN:

        pad_width = MAX_LEN - mfcc.shape[1]

        mfcc = np.pad(
            mfcc,
            pad_width=((0, 0), (0, pad_width)),
            mode="constant"
        )

    else:

        mfcc = mfcc[:, :MAX_LEN]

    return mfcc


print("\nExtracting MFCC Sequences...\n")

features = []

for path in df["Path"]:

    features.append(
        extract_features(path)
    )

X = np.array(features)

y = np.array(df["Emotion"])

print("Feature Shape :", X.shape)

print("Label Shape   :", y.shape)

print("\nOne Sample Shape :", X[0].shape)

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import TensorDataset, DataLoader

print("\nPreparing Dataset...\n")

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("Emotion Classes:")
print(encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

print("\nPyTorch Dataset Created Successfully")

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)

print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

import torch.nn as nn
import torch.optim as optim

# -----------------------------
# Device
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nDevice :", device)

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))

# -----------------------------
# CNN + BiLSTM Model
# -----------------------------

class EmotionNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=40,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm1d(64)

        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(
            64,
            128,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm1d(128)

        self.pool2 = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )

        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(256,128)

        self.fc2 = nn.Linear(128,8)

    def forward(self,x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool2(x)

        x = x.permute(0,2,1)

        output,(hidden,cell)=self.lstm(x)

        x = torch.cat((hidden[-2],hidden[-1]),dim=1)

        x = self.dropout(x)

        x = torch.relu(self.fc1(x))

        x = self.fc2(x)

        return x

model = EmotionNet().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)

print("\nModel Created Successfully\n")

print(model)

# -----------------------------
# Training
# -----------------------------

num_epochs = 50

best_test_accuracy = 0.0

train_loss_history = []
train_accuracy_history = []

test_accuracy_history = []

for epoch in range(num_epochs):

    # -------- Training --------

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs,1)

        total += labels.size(0)

        correct += (predicted==labels).sum().item()

    train_loss = running_loss/len(train_loader)

    train_accuracy = 100*correct/total

    train_loss_history.append(train_loss)

    train_accuracy_history.append(train_accuracy)

    # -------- Evaluation --------

    model.eval()

    correct = 0

    total = 0

    with torch.no_grad():

        for inputs,labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            _,predicted = torch.max(outputs,1)

            total += labels.size(0)

            correct += (predicted==labels).sum().item()

    test_accuracy = 100*correct/total

    test_accuracy_history.append(test_accuracy)

    scheduler.step(test_accuracy)

    if test_accuracy > best_test_accuracy:

        best_test_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            "models/best_emotion_model.pth"
        )

    print(
        f"Epoch {epoch+1:2d}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Test Acc: {test_accuracy:.2f}%"
    )

print("\nTraining Finished")

print(f"\nBest Test Accuracy : {best_test_accuracy:.2f}%")
# -----------------------------
# Final Evaluation
# -----------------------------

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt

model.load_state_dict(
    torch.load("models/best_emotion_model.pth")
)

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")

print(f"\nFinal Test Accuracy : {accuracy*100:.2f}%")

print("\nClassification Report\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=encoder.classes_
    )
)

print("\nConfusion Matrix\n")

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print(cm)

# -----------------------------
# Accuracy Graph
# -----------------------------

plt.figure(figsize=(8,5))

plt.plot(
    train_accuracy_history,
    label="Train Accuracy"
)

plt.plot(
    test_accuracy_history,
    label="Test Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.title("Training vs Test Accuracy")

plt.legend()

plt.grid(True)

plt.savefig(
    "outputs/accuracy_graph.png"
)

plt.close()

# -----------------------------
# Loss Graph
# -----------------------------

plt.figure(figsize=(8,5))

plt.plot(
    train_loss_history,
    label="Training Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Training Loss")

plt.legend()

plt.grid(True)

plt.savefig(
    "outputs/loss_graph.png"
)

plt.close()

print("\nGraphs Saved Successfully")

print("outputs/accuracy_graph.png")

print("outputs/loss_graph.png")

# -----------------------------
# Predict Emotion
# -----------------------------

print("\n==============================")
print("PREDICT EMOTION")
print("==============================")

audio_file = input("\nEnter WAV file path : ").strip()

if os.path.exists(audio_file):

    signal, sample_rate = librosa.load(
        audio_file,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=40
    )

    if mfcc.shape[1] < MAX_LEN:

        pad = MAX_LEN - mfcc.shape[1]

        mfcc = np.pad(
            mfcc,
            ((0,0),(0,pad)),
            mode="constant"
        )

    else:

        mfcc = mfcc[:, :MAX_LEN]

    sample = torch.tensor(
        mfcc,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    model.eval()

    with torch.no_grad():

        output = model(sample)

        predicted = torch.argmax(
            output,
            dim=1
        ).item()

    emotion = encoder.inverse_transform([predicted])[0]

    print("\nPredicted Emotion :", emotion)

else:

    print("\nFile not found.")
