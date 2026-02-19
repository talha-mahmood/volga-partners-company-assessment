"""
Audio Handler Module
Handles different audio formats and preprocessing for transcription
"""

import os
import sys
import shutil
from pathlib import Path
from typing import List, Tuple
from pydub import AudioSegment
import soundfile as sf
import numpy as np


def check_ffmpeg():
    """Check if FFmpeg is available"""
    if shutil.which('ffmpeg') is None:
        print("\n" + "="*80)
        print("ERROR: FFmpeg is not installed or not in PATH")
        print("="*80)
        print("\nFFmpeg is required for audio format conversion.")
        print("\nInstallation instructions:")
        print("  Windows (using Chocolatey): choco install ffmpeg")
        print("  Windows (manual): Download from https://ffmpeg.org/download.html")
        print("  Linux: sudo apt install ffmpeg")
        print("  macOS: brew install ffmpeg")
        print("\nAfter installation, restart your terminal/command prompt.")
        print("="*80 + "\n")
        return False
    return True


class AudioHandler:
    """
    Handles audio file format conversion and preprocessing
    """
    
    SUPPORTED_FORMATS = ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac', 'wma']
    TARGET_SAMPLE_RATE = 16000  # Whisper expects 16kHz
    
    def __init__(self, audio_path: str):
        """
        Initialize audio handler with a file path
        
        Args:
            audio_path: Path to the audio file
        """
        # Check FFmpeg availability
        if not check_ffmpeg():
            raise RuntimeError(
                "FFmpeg is not installed. Please install FFmpeg and try again. "
                "See installation instructions above."
            )
        
        self.audio_path = Path(audio_path)
        if not self.audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        self.format = self.audio_path.suffix[1:].lower()
        
        if self.format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {self.format}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )
    
    def convert_to_wav(self, output_path: str = None) -> str:
        """
        Convert audio file to WAV format if needed
        
        Args:
            output_path: Optional output path for converted file
            
        Returns:
            Path to WAV file
        """
        if self.format == 'wav':
            return str(self.audio_path)
        
        if output_path is None:
            output_path = str(self.audio_path.with_suffix('.wav'))
        
        print(f"Converting {self.format.upper()} to WAV...")
        audio = AudioSegment.from_file(str(self.audio_path), format=self.format)
        audio = audio.set_frame_rate(self.TARGET_SAMPLE_RATE)
        audio = audio.set_channels(1)  # Convert to mono
        audio.export(output_path, format='wav')
        
        return output_path
    
    def get_audio_duration(self) -> float:
        """
        Get duration of audio file in seconds
        
        Returns:
            Duration in seconds
        """
        audio = AudioSegment.from_file(str(self.audio_path), format=self.format)
        return len(audio) / 1000.0  # Convert milliseconds to seconds
    
    def chunk_audio(self, chunk_length_sec: int = 300, overlap_sec: int = 2) -> List[Tuple[str, float]]:
        """
        Split long audio files into chunks for processing
        Includes overlap to avoid cutting words at boundaries
        
        Args:
            chunk_length_sec: Length of each chunk in seconds (default 5 minutes)
            overlap_sec: Overlap between chunks in seconds (default 2 seconds)
            
        Returns:
            List of tuples (chunk_path, start_time_offset)
        """
        duration = self.get_audio_duration()
        
        # If audio is short enough, return as single chunk
        if duration <= chunk_length_sec:
            wav_path = self.convert_to_wav()
            return [(wav_path, 0.0)]
        
        print(f"Audio duration: {duration:.2f}s. Splitting into chunks...")
        
        # Load audio
        audio = AudioSegment.from_file(str(self.audio_path), format=self.format)
        audio = audio.set_frame_rate(self.TARGET_SAMPLE_RATE).set_channels(1)
        
        chunks = []
        chunk_length_ms = chunk_length_sec * 1000
        overlap_ms = overlap_sec * 1000
        
        # Create temp directory for chunks
        chunk_dir = self.audio_path.parent / f"{self.audio_path.stem}_chunks"
        chunk_dir.mkdir(exist_ok=True)
        
        start_time = 0
        chunk_index = 0
        
        while start_time < len(audio):
            end_time = min(start_time + chunk_length_ms, len(audio))
            
            # Extract chunk
            chunk = audio[start_time:end_time]
            
            # Save chunk
            chunk_path = chunk_dir / f"chunk_{chunk_index:03d}.wav"
            chunk.export(str(chunk_path), format='wav')
            
            # Store chunk path and start time offset
            chunks.append((str(chunk_path), start_time / 1000.0))
            
            # Move to next chunk (subtract overlap to avoid gaps)
            start_time = end_time - overlap_ms
            chunk_index += 1
        
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    @staticmethod
    def cleanup_chunks(chunk_paths: List[str]):
        """
        Clean up temporary chunk files
        
        Args:
            chunk_paths: List of chunk file paths to delete
        """
        for chunk_path in chunk_paths:
            chunk_file = Path(chunk_path)
            if chunk_file.exists():
                chunk_file.unlink()
        
        # Remove chunk directory if empty
        if chunk_paths:
            chunk_dir = Path(chunk_paths[0]).parent
            if chunk_dir.exists() and not any(chunk_dir.iterdir()):
                chunk_dir.rmdir()
