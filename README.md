Speech Emotion Recognition using CNN + BiLSTM



&#x20;Project Overview



Speech Emotion Recognition (SER) is a deep learning application that identifies the emotional state of a speaker from speech signals.



This project uses the RAVDESS dataset and a CNN + BiLSTM neural network implemented in PyTorch to classify speech into eight emotions.



\---



&#x20;Features



\- Speech Emotion Recognition

\- CNN + BiLSTM Deep Learning Model

\- MFCC Feature Extraction

\- GPU Training (CUDA Supported)

\- Automatic Best Model Saving

\- Classification Report

\- Confusion Matrix

\- Accuracy \& Loss Graphs

\- Predict Emotion from New Audio Files



\---



&#x20;Model Architecture



Audio (.wav)



↓



MFCC Feature Extraction (40 coefficients)



↓



Padding / Truncation



↓



1D CNN



↓



Batch Normalization



↓



Max Pooling



↓



BiLSTM



↓



Dropout



↓



Fully Connected Layer



↓



Softmax Output (8 Emotions)



\---

Dataset



Dataset Used:



RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)



Total Audio Files:



1440



Number of Classes:



8



Emotions:



\- Neutral

\- Calm

\- Happy

\- Sad

\- Angry

\- Fearful

\- Disgust

\- Surprised



\---



&#x20;Technologies Used



\- Python

\- PyTorch

\- Librosa

\- NumPy

\- Pandas

\- Scikit-learn

\- Matplotlib



\---



&#x20;Results



Best Test Accuracy



≈ 71%



Model



CNN + BiLSTM



Dataset



RAVDESS



Optimizer



AdamW



Loss Function



CrossEntropyLoss



\---



&#x20;Project Structure



```text

Emotion-Recognition-From-Speech/

│

├── dataset/

├── models/

│   └── best\_emotion\_model.pth

│

├── outputs/

│   ├── accuracy\_graph.png

│   └── loss\_graph.png

│

├── main.py

├── README.md

├── requirements.txt

└── .gitignore

```



\---



\## Installation



Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/Emotion-Recognition-From-Speech.git

```



Move into the project



```bash

cd Emotion-Recognition-From-Speech

```



Install dependencies



```bash

pip install -r requirements.txt

```



Run



```bash

python main.py

```



\---



&#x20;Predict Emotion



After training, enter the path of a WAV file.



Example



```text

dataset/Actor\_01/03-01-05-01-01-01-01.wav

```



Output



```text

Predicted Emotion : Angry

```



&#x20;Output



The project automatically generates



\- Accuracy Graph

\- Loss Graph

\- Confusion Matrix

\- Classification Report

\- Best Trained Model



\---



&#x20;Future Improvements



\- Attention Mechanism

\- Transformer Models

\- Wav2Vec 2.0

\- HuBERT

\- Data Augmentation

\- Real-Time Microphone Prediction

\- Web Interface using Streamlit



Features



\- CNN + BiLSTM Architecture

\- Real-Time Microphone Prediction

\- WAV File Emotion Prediction

\- MFCC Feature Extraction

\- GPU Support

\- Confidence Scores

\- Confusion Matrix

\- Classification Report



Upcoming Features



\- Voice Activity Detection (Silero VAD)

\- Noise Reduction

\- Audio Normalization

\- Confidence Threshold

\- Prediction History (CSV)

\- Streamlit Dashboard

\---



&#x20;**Author**



**Karunendra**



**B.Tech Information Technology**



**Rajiv Gandhi Institute of Petroleum Technology (RGIPT)**



\---



&#x20;If you found this project useful, consider giving it a star.

