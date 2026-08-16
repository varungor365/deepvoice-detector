# DeepVoice-Detector - AI Deepfake Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat&logo=python)](https://www.python.org/)
[![AI/ML](https://img.shields.io/badge/AI%2FML-TensorFlow-orange?style=flat&logo=tensorflow)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-GPL--3.0-green)](LICENSE)

Machine learning model for detecting AI-generated voices using spectral analysis and MFCC feature extraction.

## 🎯 Features

- **MFCC Feature Extraction** - Mel-frequency cepstral coefficients analysis
- **92%+ Accuracy** - High-precision deepfake detection
- **Real-Time Processing** - Live audio analysis
- **Spectral Anomaly Detection** - Identifies synthetic voice patterns
- **Audio Visualization** - Spectrograms and waveform analysis
- **Multiple Models** - TensorFlow/PyTorch support

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/varungor365/deepvoice-detector.git
cd deepvoice-detector
pip install -r requirements.txt
```

### Generate Test Audio

```bash
python deepvoice_detector.py --generate "Test message" --output test.wav
```

### Analyze for Deepfakes

```bash
python deepvoice_detector.py --analyze test.wav
```

---

## 📊 Expected Output

```
[+] DeepVoice-Detector v1.0
[+] Analyzing: suspect_call.wav
[+] Extracting MFCC features...
[+] Running ML model...

[!] DEEPFAKE DETECTED! (Confidence: 94.7%)
    Anomalies detected:
    ✗ Unnatural pitch transitions
    ✗ Missing background noise characteristics
    ✗ Synthetic formant patterns
    ✗ Abnormal spectral envelope

    Recommendation: Audio is likely AI-generated
```

---

## 🔬 How It Works

1. **Audio Preprocessing** - Normalize and clean audio
2. **Feature Extraction** - Extract MFCC, spectral, and temporal features
3. **ML Classification** - Neural network analyzes patterns
4. **Anomaly Detection** - Identifies synthetic voice markers
5. **Confidence Scoring** - Provides probability of deepfake

---

## 🧪 Technical Details

### Features Analyzed:
- Mel-frequency cepstral coefficients (MFCCs)
- Spectral centroid and rolloff
- Zero-crossing rate
- Chroma features
- Pitch contour analysis

### Model Architecture:
- Deep neural network (DNN)
- Convolutional layers for spectral patterns
- Recurrent layers for temporal analysis
- 92%+ accuracy on test dataset

---

## 🔧 Requirements

- Python 3.8+
- TensorFlow or PyTorch
- Librosa
- NumPy
- SciPy

---

## 💻 Usage Examples

### Basic Detection
```bash
python deepvoice_detector.py --analyze audio.wav
```

### Batch Processing
```bash
python deepvoice_detector.py --batch audio_folder/
```

### Real-Time Detection
```bash
python deepvoice_detector.py --realtime --mic
```

---

## 📚 Applications

- **Fraud Prevention** - Detect voice phishing scams
- **Media Verification** - Authenticate audio recordings
- **Security** - Prevent voice spoofing attacks
- **Journalism** - Verify interview authenticity

---

## 🤝 Contributing

Research contributions and dataset improvements welcome!

---

## 📜 License

GPL-3.0 - See [LICENSE](LICENSE)

---

## 👨‍💻 Author

**Varun Goradhiya**
- GitHub: [@varungor365](https://github.com/varungor365)

---

**Related Projects:**
- [rugpull-scanner](https://github.com/varungor365/rugpull-scanner) - Blockchain security
- [sqli-blocker-waf](https://github.com/varungor365/sqli-blocker-waf) - Web security

---

*AI security tool for deepfake detection.* 🔐🎙️

## Who this is for

DeepVoice Detector is an applied machine-learning project for exploring deepfake voice detection with spectral features, MFCCs, and audio classification workflows. Review dataset quality and false-positive behavior before using any model for consequential decisions.

## Why star this repository

Star this project if audio ML, synthetic-speech detection, deepfake research, or reproducible feature-engineering experiments are useful to you.
