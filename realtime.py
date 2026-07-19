import torch
import torch.nn as nn
import numpy as np
import librosa
import sounddevice as sd
from sklearn.preprocessing import LabelEncoder

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40
MAX_LEN = 173

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

emotion_names = [
    "Angry",
    "Calm",
    "Disgust",
    "Fearful",
    "Happy",
    "Neutral",
    "Sad",
    "Surprised"
]

encoder = LabelEncoder()
encoder.fit(emotion_names)


class EmotionNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(
            40,
            64,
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

model.load_state_dict(
    torch.load(
        "models/best_emotion_model.pth",
        map_location=device
    )
)

model.eval()

print("="*50)
print("REAL TIME SPEECH EMOTION RECOGNITION")
print("="*50)
print("Model Loaded Successfully")
print("Press Ctrl+C to Exit\n")

def record_audio():

    print("Speak now...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    print("Recording Complete")

    return audio.flatten()


def extract_features(signal):

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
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

    return sample


def predict(sample):

    with torch.no_grad():

        output = model(sample)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    emotion = encoder.inverse_transform(
        [predicted.item()]
    )[0]

    return emotion, probabilities.squeeze().cpu().numpy()

print("=" * 50)
print("REAL-TIME SPEECH EMOTION RECOGNITION")
print("=" * 50)

try:

    while True:

        print("\nRecording for", DURATION, "seconds...")

        signal = record_audio()

        sample = extract_features(signal)

        emotion, probabilities = predict(sample)

        print("\nPredicted Emotion :", emotion)

        print("\nConfidence Scores")

        for name, prob in zip(encoder.classes_, probabilities):

            print(f"{name:<12}: {prob*100:.2f}%")

        print("\n" + "-" * 50)

except KeyboardInterrupt:

    print("\nProgram Stopped.")

except Exception as e:

    print("\nError :", e)