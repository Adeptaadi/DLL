# Speech Commands & Audio Processing Dataset

## Overview
This dataset contains spoken audio clips designed for Keyword Spotting (KWS), Audio Classification, Speech-to-Text (STT), and Text-to-Speech (TTS) integration pipelines. It supports both the official Google Speech Commands v0.02 dataset and a deterministic offline synthetic audio generation fallback using SciPy.

- **Audio Format:** 1-second single-channel (mono) audio waveforms
- **Sampling Rate:** $16,000\text{ Hz}$ ($16\text{ kHz}$)
- **Standard Frame Length:** 16,000 samples per clip
- **Feature Extraction:** Mel-Frequency Cepstral Coefficients (MFCC: 40 coefficients $\times$ 32 time frames)
- **Target Vocabulary:** 10 core command keywords (`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`)

## Files in this Directory
- `audio_commands_sample.csv`: Metadata registry detailing sample keywords, fundamental frequencies, and sampling parameters.
- `README.md`: Dataset guide and extraction code.

## Loading in Python

### Method 1: Via Hugging Face `datasets` (Google Speech Commands)
```python
from datasets import load_dataset

dataset = load_dataset("speech_commands", "v0.02")
train_audio = dataset["train"]
print(f"Total training clips: {len(train_audio)}")
print(train_audio[0])  # Contains 'audio' dictionary with 'array' and 'sampling_rate'
```

### Method 2: Offline Synthetic Audio Waveform Generation (SciPy)
```python
import numpy as np

def generate_tone(freq=440, duration=1.0, sr=16000):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    noise = np.random.randn(len(t)) * 0.05
    waveform = np.sin(2 * np.pi * freq * t) + noise
    return waveform.astype(np.float32)

audio_clip = generate_tone(freq=440)
print(f"Generated clip shape: {audio_clip.shape}")  # (16000,)
```
