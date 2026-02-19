"""
Transcription Service Module
Core transcription functionality using OpenAI Whisper
"""

import whisper
import torch
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import json
from tqdm import tqdm
from audio_handler import AudioHandler


@dataclass
class TranscriptionSegment:
    """
    Represents a transcribed segment with timing information
    """
    id: int
    start: float  # Start time in seconds
    end: float    # End time in seconds
    text: str
    
    def to_dict(self) -> dict:
        """Convert segment to dictionary"""
        return asdict(self)


@dataclass
class TranscriptionResult:
    """
    Complete transcription result with metadata
    """
    audio_file: str
    language: str
    duration: float
    full_text: str
    segments: List[TranscriptionSegment]
    
    def to_dict(self) -> dict:
        """Convert result to dictionary"""
        return {
            'audio_file': self.audio_file,
            'language': self.language,
            'duration': self.duration,
            'full_text': self.full_text,
            'segments': [seg.to_dict() for seg in self.segments]
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert result to JSON string"""
        return json.dumps(self.to_dict(), indent=indent)
    
    def save_to_file(self, output_path: str):
        """Save transcription to JSON file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(self.to_json())
        print(f"Transcription saved to: {output_path}")


class TranscriptionService:
    """
    Service for transcribing audio files using Whisper
    """
    
    # Available Whisper models (trade-off between speed and accuracy)
    MODELS = {
        'tiny': 'Fastest, least accurate',
        'base': 'Fast, decent accuracy',
        'small': 'Good balance',
        'medium': 'Better accuracy, slower',
        'large': 'Best accuracy, slowest'
    }
    
    def __init__(self, model_size: str = 'base', device: str = None):
        """
        Initialize transcription service
        
        Args:
            model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
            device: Device to run model on ('cuda', 'cpu', or None for auto-detect)
        """
        if model_size not in self.MODELS:
            raise ValueError(
                f"Invalid model size: {model_size}. "
                f"Choose from: {', '.join(self.MODELS.keys())}"
            )
        
        self.model_size = model_size
        
        # Auto-detect device if not specified
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Loading Whisper model '{model_size}' on {self.device}...")
        self.model = whisper.load_model(model_size, device=self.device)
        print(f"Model loaded successfully!")
    
    def transcribe(
        self, 
        audio_path: str, 
        language: Optional[str] = None,
        chunk_length_sec: int = 300,
        verbose: bool = True
    ) -> TranscriptionResult:
        """
        Transcribe an audio file with timestamps
        
        Args:
            audio_path: Path to audio file
            language: Optional language code (e.g., 'en', 'es'). If None, auto-detect
            chunk_length_sec: Maximum chunk length for long files (seconds)
            verbose: Show progress information
            
        Returns:
            TranscriptionResult object with full transcription and segments
        """
        # Initialize audio handler
        audio_handler = AudioHandler(audio_path)
        duration = audio_handler.get_audio_duration()
        
        if verbose:
            print(f"\nTranscribing: {audio_path}")
            print(f"Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        
        # Handle long files by chunking
        if duration > chunk_length_sec:
            return self._transcribe_long_audio(
                audio_handler, language, chunk_length_sec, verbose
            )
        else:
            return self._transcribe_single_file(
                audio_handler, audio_path, language, verbose, time_offset=0.0
            )
    
    def _transcribe_single_file(
        self,
        audio_handler: AudioHandler,
        audio_path: str,
        language: Optional[str],
        verbose: bool,
        time_offset: float = 0.0
    ) -> TranscriptionResult:
        """
        Transcribe a single audio file or chunk
        
        Args:
            audio_handler: AudioHandler instance
            audio_path: Path to audio file
            language: Optional language code
            verbose: Show progress
            time_offset: Time offset for chunks (in seconds)
            
        Returns:
            TranscriptionResult
        """
        # Convert to WAV if needed
        wav_path = audio_handler.convert_to_wav()
        
        # Transcribe with Whisper
        if verbose:
            print(f"Transcribing with Whisper...")
        
        result = self.model.transcribe(
            wav_path,
            language=language,
            task='transcribe',
            verbose=False
        )
        
        # Parse segments with timestamps
        segments = []
        for idx, segment in enumerate(result['segments']):
            seg = TranscriptionSegment(
                id=idx,
                start=segment['start'] + time_offset,
                end=segment['end'] + time_offset,
                text=segment['text'].strip()
            )
            segments.append(seg)
        
        # Get detected language
        detected_language = result.get('language', 'unknown')
        
        # Create result object
        transcription = TranscriptionResult(
            audio_file=audio_path,
            language=detected_language,
            duration=audio_handler.get_audio_duration(),
            full_text=result['text'].strip(),
            segments=segments
        )
        
        if verbose:
            print(f"Transcription complete! Language: {detected_language}")
            print(f"Segments: {len(segments)}")
        
        return transcription
    
    def _transcribe_long_audio(
        self,
        audio_handler: AudioHandler,
        language: Optional[str],
        chunk_length_sec: int,
        verbose: bool
    ) -> TranscriptionResult:
        """
        Transcribe long audio file by processing in chunks
        
        Args:
            audio_handler: AudioHandler instance
            language: Optional language code
            chunk_length_sec: Chunk length in seconds
            verbose: Show progress
            
        Returns:
            Combined TranscriptionResult
        """
        if verbose:
            print("\n=== Processing long audio file ===")
        
        # Split into chunks
        chunks = audio_handler.chunk_audio(chunk_length_sec=chunk_length_sec)
        
        all_segments = []
        full_text_parts = []
        detected_language = language
        segment_id = 0
        
        # Process each chunk
        for idx, (chunk_path, time_offset) in enumerate(tqdm(chunks, desc="Processing chunks")):
            if verbose:
                print(f"\nChunk {idx+1}/{len(chunks)} (offset: {time_offset:.2f}s)")
            
            # Create handler for chunk
            chunk_handler = AudioHandler(chunk_path)
            
            # Transcribe chunk
            chunk_result = self._transcribe_single_file(
                chunk_handler,
                chunk_path,
                language,
                verbose=False,
                time_offset=time_offset
            )
            
            # Collect results
            full_text_parts.append(chunk_result.full_text)
            
            # Re-number segments and add to combined list
            for seg in chunk_result.segments:
                seg.id = segment_id
                all_segments.append(seg)
                segment_id += 1
            
            if detected_language is None:
                detected_language = chunk_result.language
        
        # Cleanup chunk files
        if verbose:
            print("\nCleaning up temporary files...")
        AudioHandler.cleanup_chunks([chunk_path for chunk_path, _ in chunks])
        
        # Combine results
        combined_result = TranscriptionResult(
            audio_file=audio_handler.audio_path.name,
            language=detected_language or 'unknown',
            duration=audio_handler.get_audio_duration(),
            full_text=' '.join(full_text_parts),
            segments=all_segments
        )
        
        if verbose:
            print(f"\n=== Transcription Complete ===")
            print(f"Total segments: {len(all_segments)}")
            print(f"Language: {detected_language}")
        
        return combined_result
    
    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """
        Format seconds as HH:MM:SS.mmm
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted timestamp string
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
    
    def print_transcript(self, result: TranscriptionResult, show_timestamps: bool = True):
        """
        Pretty print transcription result
        
        Args:
            result: TranscriptionResult to print
            show_timestamps: Whether to show timestamps
        """
        print("\n" + "="*80)
        print(f"TRANSCRIPTION: {result.audio_file}")
        print(f"Language: {result.language} | Duration: {result.duration:.2f}s | Segments: {len(result.segments)}")
        print("="*80 + "\n")
        
        if show_timestamps:
            for seg in result.segments:
                start_time = self.format_timestamp(seg.start)
                end_time = self.format_timestamp(seg.end)
                print(f"[{start_time} -> {end_time}]")
                print(f"  {seg.text}\n")
        else:
            print(result.full_text)
        
        print("="*80)
