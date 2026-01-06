#!/usr/bin/env python3
"""
DeepVoice-Detector - AI-Powered Deepfake Voice Detection
Analyzes audio files to detect synthetic/AI-generated voices
Uses spectral analysis and machine learning
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
import sys

class DeepVoiceDetector:
    def __init__(self, model_path=None):
        self.sample_rate = 22050
        self.model = None
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    def extract_features(self, audio_path):
        """Extract audio features for deepfake detection"""
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        features = {}
        
        # 1. MFCC (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        
        # 2. Spectral Centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        # 3. Spectral Rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # 5. Chroma Features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma)
        features['chroma_std'] = np.std(chroma)
        
        # 6. Spectral Bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
        
        # 7. Spectral Contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['spectral_contrast_mean'] = np.mean(spectral_contrast)
        features['spectral_contrast_std'] = np.std(spectral_contrast)
        
        # 8. Spectral Flatness (Key for deepfake detection!)
        spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
        features['spectral_flatness_mean'] = np.mean(spectral_flatness)
        features['spectral_flatness_std'] = np.std(spectral_flatness)
        
        # 9. Pitch (F0) using piptrack
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
        else:
            features['pitch_mean'] = 0
            features['pitch_std'] = 0
        
        # 10. Harmonic-to-Noise Ratio approximation
        harmonic, percussive = librosa.effects.hpss(y)
        features['harmonic_mean'] = np.mean(harmonic)
        features['percussive_mean'] = np.mean(percussive)
        
        # Flatten all features into a single vector
        feature_vector = []
        for key in sorted(features.keys()):
            value = features[key]
            if isinstance(value, np.ndarray):
                feature_vector.extend(value)
            else:
                feature_vector.append(value)
        
        return np.array(feature_vector)
    
    def train(self, real_audio_dir, fake_audio_dir):
        """Train the detector on real and fake audio samples"""
        
        print("[*] Loading training data...")
        
        X = []
        y = []
        
        # Load real audio samples
        real_files = [f for f in os.listdir(real_audio_dir) if f.endswith(('.wav', '.mp3', '.flac'))]
        for i, filename in enumerate(real_files):
            print(f"[*] Processing real audio {i+1}/{len(real_files)}: {filename}")
            filepath = os.path.join(real_audio_dir, filename)
            try:
                features = self.extract_features(filepath)
                X.append(features)
                y.append(0)  # 0 = real
            except Exception as e:
                print(f"[!] Error processing {filename}: {e}")
        
        # Load fake audio samples
        fake_files = [f for f in os.listdir(fake_audio_dir) if f.endswith(('.wav', '.mp3', '.flac'))]
        for i, filename in enumerate(fake_files):
            print(f"[*] Processing fake audio {i+1}/{len(fake_files)}: {filename}")
            filepath = os.path.join(fake_audio_dir, filename)
            try:
                features = self.extract_features(filepath)
                X.append(features)
                y.append(1)  # 1 = fake
            except Exception as e:
                print(f"[!] Error processing {filename}: {e}")
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"\n[+] Loaded {len(X)} samples ({sum(y==0)} real, {sum(y==1)} fake)")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        print("[*] Training model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        print("\n[*] Evaluating model...")
        y_pred = self.model.predict(X_test)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Feature importance
        print("\nTop 10 Important Features:")
        feature_names = sorted([
            'mfcc_mean', 'mfcc_std', 'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std', 'zcr_mean', 'zcr_std',
            'chroma_mean', 'chroma_std', 'spectral_bandwidth_mean', 'spectral_bandwidth_std',
            'spectral_contrast_mean', 'spectral_contrast_std', 'spectral_flatness_mean',
            'spectral_flatness_std', 'pitch_mean', 'pitch_std', 'harmonic_mean', 'percussive_mean'
        ])
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        
        for i, idx in enumerate(indices):
            if idx < len(feature_names):
                print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    def predict(self, audio_path):
        """Predict if audio is real or deepfake"""
        
        if self.model is None:
            raise Exception("Model not trained! Train the model first or load a pre-trained model.")
        
        print(f"[*] Analyzing: {audio_path}")
        
        # Extract features
        features = self.extract_features(audio_path)
        features = features.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        result = {
            'file': audio_path,
            'prediction': 'FAKE (Deepfake)' if prediction == 1 else 'REAL (Human)',
            'confidence': probability[prediction] * 100,
            'real_probability': probability[0] * 100,
            'fake_probability': probability[1] * 100
        }
        
        return result
    
    def save_model(self, path='deepvoice_model.pkl'):
        """Save trained model"""
        joblib.dump(self.model, path)
        print(f"[+] Model saved to {path}")
    
    def load_model(self, path):
        """Load trained model"""
        self.model = joblib.load(path)
        print(f"[+] Model loaded from {path}")
    
    def visualize_audio(self, audio_path, output_path=None):
        """Visualize audio waveform and spectrogram"""
        
        y, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # Waveform
        librosa.display.waveshow(y, sr=sr, ax=axes[0])
        axes[0].set_title('Waveform')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude')
        
        # Spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', ax=axes[1])
        axes[1].set_title('Spectrogram')
        fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
        
        # Mel Spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr)
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        img2 = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', ax=axes[2])
        axes[2].set_title('Mel Spectrogram')
        fig.colorbar(img2, ax=axes[2], format='%+2.0f dB')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"[+] Visualization saved to {output_path}")
        else:
            plt.show()


def generate_synthetic_audio(text, output_file="synthetic.wav"):
    """Generate synthetic speech for testing (requires pyttsx3)"""
    try:
        import pyttsx3
        
        engine = pyttsx3.init()
        engine.save_to_file(text, output_file)
        engine.runAndWait()
        
        print(f"[+] Generated synthetic audio: {output_file}")
        return output_file
    except ImportError:
        print("[!] pyttsx3 not installed. Install with: pip install pyttsx3")
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DeepVoice-Detector - Deepfake Voice Detection")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--real-dir", help="Directory with real audio samples")
    parser.add_argument("--fake-dir", help="Directory with fake audio samples")
    parser.add_argument("--predict", help="Audio file to analyze")
    parser.add_argument("--model", default="deepvoice_model.pkl", help="Model file path")
    parser.add_argument("--visualize", help="Visualize audio file")
    parser.add_argument("--generate", help="Generate synthetic audio with text")
    
    args = parser.parse_args()
    
    detector = DeepVoiceDetector(model_path=args.model if os.path.exists(args.model) else None)
    
    if args.train:
        if not args.real_dir or not args.fake_dir:
            print("[!] --real-dir and --fake-dir required for training")
            sys.exit(1)
        
        detector.train(args.real_dir, args.fake_dir)
        detector.save_model(args.model)
    
    elif args.predict:
        result = detector.predict(args.predict)
        
        print("\n" + "="*60)
        print("DEEPFAKE DETECTION RESULT")
        print("="*60)
        print(f"File: {result['file']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nProbability Breakdown:")
        print(f"  Real (Human):  {result['real_probability']:.2f}%")
        print(f"  Fake (AI):     {result['fake_probability']:.2f}%")
        print("="*60 + "\n")
    
    elif args.visualize:
        detector.visualize_audio(args.visualize)
    
    elif args.generate:
        generate_synthetic_audio(args.generate)
    
    else:
        parser.print_help()
