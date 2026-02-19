# Audio Transcription Pipeline

A robust, production-ready transcription pipeline that converts audio files into text with precise timestamps. Built using OpenAI's Whisper for state-of-the-art transcription accuracy.

## 🎯 Features

- **Multiple Audio Format Support**: WAV, MP3, OGG, FLAC, M4A, AAC, WMA
- **Timestamped Transcriptions**: Word-level timing information for each segment
- **Long Audio File Handling**: Automatic chunking for processing large files
- **Language Detection**: Automatic language detection or manual specification
- **Flexible Model Selection**: Choose between speed and accuracy
- **CLI and Python API**: Use as command-line tool or import as library
- **Structured Output**: JSON export with full metadata

---

## 📋 Part 1: Requirements Implementation

### 1. Accept Audio Files (WAV, MP3, etc.)

The pipeline accepts various audio formats through the `AudioHandler` class:

```python
from audio_handler import AudioHandler

handler = AudioHandler(audio_path)  # or .wav, .ogg, .flac, .m4a, etc.
```

**Supported Formats:**
- WAV (Waveform Audio File)
- MP3 (MPEG Audio Layer III)
- OGG (Ogg Vorbis)
- FLAC (Free Lossless Audio Codec)
- M4A (MPEG-4 Audio)
- AAC (Advanced Audio Coding)
- WMA (Windows Media Audio)

### 2. Transcribe Spoken Language into Text

The `TranscriptionService` uses OpenAI's Whisper model for accurate speech-to-text:

```python
from transcription_service import TranscriptionService

service = TranscriptionService(model_size='base')
result = service.transcribe('audio.mp3')

print(result.full_text)
# Output: "Hello, this is a test transcription..."
```

### 3. Return Transcription with Timestamps per Segment

Each transcription includes detailed timestamp information:

```python
result = service.transcribe('audio.mp3')

for segment in result.segments:
    print(f"[{segment.start:.2f}s - {segment.end:.2f}s]: {segment.text}")

# Output:
# [0.00s - 3.50s]: Hello, this is a test transcription.
# [3.50s - 7.20s]: The weather is nice today.
# [7.20s - 11.00s]: Let's discuss the project details.
```

**Output Structure:**
```json
{
  "audio_file": "audio.mp3",
  "language": "en",
  "duration": 125.5,
  "full_text": "Complete transcription text...",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.5,
      "text": "Hello, this is a test transcription."
    },
    {
      "id": 1,
      "start": 3.5,
      "end": 7.2,
      "text": "The weather is nice today."
    }
  ]
}
```

---

## Handling Different Audio Formats

### Strategy

The pipeline uses a **multi-layered approach** to handle different audio formats:

1. **Format Detection**: Automatically detect format from file extension
2. **Validation**: Verify format is supported before processing
3. **Conversion**: Convert all formats to WAV (16kHz, mono) for consistent processing
4. **Normalization**: Standardize sample rate and channels

### Implementation

**AudioHandler Class** (`audio_handler.py`):

```python
class AudioHandler:
    SUPPORTED_FORMATS = ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac', 'wma']
    TARGET_SAMPLE_RATE = 16000  # Whisper expects 16kHz
    
    def convert_to_wav(self, output_path: str = None) -> str:
        """Convert audio file to WAV format if needed"""
        if self.format == 'wav':
            return str(self.audio_path)
        
        audio = AudioSegment.from_file(str(self.audio_path), format=self.format)
        audio = audio.set_frame_rate(self.TARGET_SAMPLE_RATE)
        audio = audio.set_channels(1)  # Convert to mono
        audio.export(output_path, format='wav')
        
        return output_path
```

### Why This Approach?

**Benefits:**
- **Consistency**: Whisper expects 16kHz mono audio - conversion ensures compatibility
- **Quality**: Maintains audio quality through lossless conversion
- **Flexibility**: Easy to add new formats by updating the supported list
- **Reliability**: Pydub handles complex codec differences transparently

**Libraries Used:**
- **pydub**: High-level audio manipulation (format conversion)
- **soundfile**: Low-level audio I/O operations
- **ffmpeg** (optional): Backend for format decoding/encoding

---

## Dealing with Long Audio Files

### The Challenge

Processing very long audio files (e.g., 2-hour podcasts, meetings) poses several challenges:

1. **Memory Constraints**: Loading entire file into memory may cause OOM errors
2. **Model Limitations**: Some models have maximum input length
3. **Processing Time**: Long files take significant time to process
4. **Context Loss**: Simple splitting can cut off words mid-sentence

### Solution: Intelligent Chunking with Overlap

The pipeline implements **smart chunking** with overlapping segments:

```python
def chunk_audio(self, chunk_length_sec: int = 300, overlap_sec: int = 2):
    """
    Split long audio files into chunks for processing
    Includes overlap to avoid cutting words at boundaries
    """
    duration = self.get_audio_duration()
    
    if duration <= chunk_length_sec:
        return [(wav_path, 0.0)]  # Return as single chunk
    
    chunks = []
    chunk_length_ms = chunk_length_sec * 1000
    overlap_ms = overlap_sec * 1000
    
    start_time = 0
    while start_time < len(audio):
        end_time = min(start_time + chunk_length_ms, len(audio))
        chunk = audio[start_time:end_time]
        
        # Save chunk with time offset
        chunks.append((chunk_path, start_time / 1000.0))
        
        # Move to next chunk with overlap
        start_time = end_time - overlap_ms
    
    return chunks
```

### Key Features

**1. Configurable Chunk Size**
```python
# Process in 5-minute chunks (default)
result = service.transcribe('long_audio.mp3', chunk_length_sec=300)

# Process in 10-minute chunks for faster processing
result = service.transcribe('long_audio.mp3', chunk_length_sec=600)
```

**2. Overlapping Segments**
- Default 2-second overlap between chunks
- Prevents cutting words or sentences mid-speech
- Ensures context continuity

**3. Timestamp Preservation**
- Each chunk knows its time offset
- Timestamps adjusted automatically in final output
- Segments maintain correct absolute timing

**4. Memory Efficiency**
- Only one chunk loaded in memory at a time
- Temporary chunk files cleaned up after processing
- Supports files of any length

### Processing Flow

```
Long Audio File (90 minutes)
           ↓
┌──────────────────────────────────────┐
│  Split into chunks (5 min each)     │
│  with 2-second overlap               │
└──────────────────────────────────────┘
           ↓
    Chunk 1 [0:00 - 5:00]
    Chunk 2 [4:58 - 9:58]
    Chunk 3 [9:56 - 14:56]
    ...
    Chunk 18 [85:00 - 90:00]
           ↓
┌──────────────────────────────────────┐
│  Transcribe each chunk separately    │
└──────────────────────────────────────┘
           ↓
┌──────────────────────────────────────┐
│  Combine results with time offsets   │
│  Re-number segments sequentially     │
└──────────────────────────────────────┘
           ↓
    Final Transcription (all segments with correct timestamps)
```

### Example Output

```python
# Long file transcription
service = TranscriptionService(model_size='base')
result = service.transcribe('2hour_podcast.mp3')

# Processing automatically chunks the file
# Output:
# Audio duration: 7200.00s. Splitting into chunks...
# Created 24 chunks
# Processing chunks: 100%|████████| 24/24
# Cleaning up temporary files...
# Transcription Complete
# Total segments: 1456
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- FFmpeg (for audio format conversion)

### Install FFmpeg

**Windows:**
```powershell
# Using Chocolatey
choco install ffmpeg

# Or download from: https://ffmpeg.org/download.html
```

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

### Install Python Dependencies

```bash
# Clone or download the project
cd volga-partners-assessment

# Install requirements
pip install -r requirements.txt
```

**Note:** First run will download the Whisper model (~150MB for 'base' model).

---

## 📖 Usage

### Command Line Interface

**Basic Usage:**
```bash
python main.py audio.mp3
```

**Specify Output File:**
```bash
python main.py audio.mp3 -o transcription.json
```

**Use Different Model:**
```bash
# Faster but less accurate
python main.py audio.mp3 -m tiny

# Better accuracy but slower
python main.py audio.mp3 -m medium
```

**Specify Language:**
```bash
python main.py audio.mp3 -l en
```

**Process Long File:**
```bash
python main.py long_podcast.mp3 --chunk-size 600
```

**All Options:**
```bash
python main.py -h
```

### Python API

**Basic Transcription:**
```python
from transcription_service import TranscriptionService

service = TranscriptionService(model_size='base')
result = service.transcribe('audio.mp3')

# Access full text
print(result.full_text)

# Access segments with timestamps
for seg in result.segments:
    print(f"[{seg.start:.2f}s]: {seg.text}")

# Save to JSON
result.save_to_file('output.json')
```

**Advanced Usage:**
```python
# Specify language for faster processing
result = service.transcribe('audio.mp3', language='en')

# Custom chunk size for long files
result = service.transcribe('long_audio.wav', chunk_length_sec=600)

# Print formatted transcript
service.print_transcript(result, show_timestamps=True)
```

---

## Model Selection

Whisper offers multiple models with different speed/accuracy trade-offs:

| Model  | Size  | Speed      | Accuracy   | Use Case |
|--------|-------|------------|------------|----------|
| tiny   | 39M   | Fastest    | Good       | Real-time, drafts |
| base   | 74M   | Fast       | Better     | **Recommended default** |
| small  | 244M  | Moderate   | Good       | Balanced quality |
| medium | 769M  | Slow       | Great      | High accuracy needed |
| large  | 1550M | Slowest    | Best       | Maximum accuracy |

```python
# Choose based on your needs
service = TranscriptionService(model_size='base')  # Good balance
service = TranscriptionService(model_size='large') # Best accuracy
```

---

## 📁 Project Structure

```
volga-partners-assessment/
├── audio_handler.py          # Audio format handling and chunking
├── transcription_service.py  # Core transcription logic
├── main.py                   # CLI interface
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Testing

### Test with Sample Audio

Create a test audio file or use an existing one:

```bash
python main.py test_audio.mp3 -m base -o test_output.json
```

### Example Test Cases

**Test 1: Short Audio (< 5 minutes)**
```bash
python main.py short_audio.wav
```

**Test 2: Multiple Formats**
```bash
python main.py audio.mp3
python main.py audio.wav
python main.py audio.ogg
```

**Test 3: Long Audio**
```bash
python main.py long_podcast.mp3 --chunk-size 300
```

**Test 4: Different Languages**
```bash
python main.py spanish_audio.mp3 -l es
python main.py french_audio.mp3 -l fr
```

---

## Output Format

### JSON Structure

```json
{
  "audio_file": "sample.mp3",
  "language": "en",
  "duration": 125.5,
  "full_text": "This is the complete transcription text...",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.5,
      "text": "This is the first segment."
    },
    {
      "id": 1,
      "start": 3.5,
      "end": 7.2,
      "text": "This is the second segment."
    }
  ]
}
```

### Console Output

```
================================================================================
TRANSCRIPTION: audio.mp3
Language: en | Duration: 125.50s | Segments: 35
================================================================================

[00:00:00.000 -> 00:00:03.500]
  This is the first segment.

[00:00:03.500 -> 00:00:07.200]
  This is the second segment.

[00:00:07.200 -> 00:00:11.000]
  This is the third segment.

================================================================================
```

---

## Performance Considerations

### Optimization Tips

1. **Use GPU if available**: Whisper runs much faster on CUDA-enabled GPUs
   ```python
   service = TranscriptionService(model_size='base', device='cuda')
   ```

2. **Choose appropriate model**: Don't use 'large' model unless accuracy is critical

3. **Specify language**: Skip auto-detection for 30% speed boost
   ```python
   result = service.transcribe('audio.mp3', language='en')
   ```

4. **Adjust chunk size**: Larger chunks = fewer iterations
   ```python
   result = service.transcribe('long.mp3', chunk_length_sec=600)
   ```

### Benchmarks (Approximate)

**Hardware: Modern CPU (no GPU)**

| Audio Length | Model | Processing Time |
|--------------|-------|-----------------|
| 5 minutes    | tiny  | ~30 seconds     |
| 5 minutes    | base  | ~1 minute       |
| 5 minutes    | small | ~2 minutes      |
| 1 hour       | base  | ~12 minutes     |

**Hardware: NVIDIA GPU (CUDA)**

| Audio Length | Model | Processing Time |
|--------------|-------|-----------------|
| 5 minutes    | base  | ~15 seconds     |
| 1 hour       | base  | ~3 minutes      |
| 1 hour       | large | ~7 minutes      |

---

## Future Enhancements

Potential improvements for production deployment:

1. **Speaker Diarization**: Identify different speakers
2. **Punctuation Enhancement**: Better sentence structure
3. **Confidence Scores**: Per-word confidence metrics
4. **Real-time Streaming**: Process audio as it's recorded
5. **Custom Vocabulary**: Domain-specific terminology
6. **Multi-threaded Processing**: Parallel chunk processing
7. **Web API**: REST API for remote transcription
8. **Database Integration**: Store results in database

---

## Engineering Decisions

### Why Whisper?

- **Accuracy**: State-of-the-art transcription quality
- **Multilingual**: Supports 99+ languages
- **Open Source**: No API costs or rate limits
- **Active Development**: Regular updates and improvements

### Why Chunking Approach?

- **Scalability**: Handles files of any length
- **Memory Efficient**: Constant memory usage
- **Fault Tolerant**: Can resume from failed chunks
- **Parallelizable**: Easy to extend for concurrent processing

### Why Python?

- **Rich Ecosystem**: Excellent audio/ML libraries
- **Whisper Native**: Whisper is built in Python
- **Rapid Development**: Quick to implement and test
- **Wide Adoption**: Easy for teams to maintain

---

## Author

Created by: Talha Mahmood


## Support

For questions or issues, please contact: talhamahmood1261@gmail.com
