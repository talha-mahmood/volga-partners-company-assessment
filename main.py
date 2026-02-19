"""
Main CLI for Transcription Pipeline
"""

import argparse
import sys
from pathlib import Path
from transcription_service import TranscriptionService


def main():
    """
    Main entry point for transcription pipeline
    """
    parser = argparse.ArgumentParser(
        description='Transcription Pipeline - Convert audio to text with timestamps',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic transcription
  python main.py audio.mp3
  
  # Specify output file
  python main.py audio.mp3 -o output.json
  
  # Use larger model for better accuracy
  python main.py audio.wav -m medium
  
  # Specify language (faster processing)
  python main.py audio.mp3 -l en
  
  # Process long file with custom chunk size
  python main.py long_audio.mp3 --chunk-size 600
        """
    )
    
    # Required arguments
    parser.add_argument(
        'audio_file',
        type=str,
        help='Path to audio file (supports WAV, MP3, OGG, FLAC, M4A, AAC, WMA)'
    )
    
    # Optional arguments
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output JSON file path (default: <audio_file>.json)'
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        default='base',
        help='Whisper model size (default: base). Larger = more accurate but slower'
    )
    
    parser.add_argument(
        '-l', '--language',
        type=str,
        default=None,
        help='Language code (e.g., en, es, fr). If not specified, auto-detect'
    )
    
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=300,
        help='Chunk size in seconds for long audio files (default: 300)'
    )
    
    parser.add_argument(
        '--no-timestamps',
        action='store_true',
        help='Hide timestamps in console output'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress progress messages'
    )
    
    args = parser.parse_args()
    
    # Validate audio file
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)
    
    # Set output path
    if args.output is None:
        output_path = audio_path.with_suffix('.json')
    else:
        output_path = Path(args.output)
    
    try:
        # Initialize transcription service
        service = TranscriptionService(
            model_size=args.model,
            device=None  # Auto-detect
        )
        
        # Transcribe audio
        result = service.transcribe(
            audio_path=str(audio_path),
            language=args.language,
            chunk_length_sec=args.chunk_size,
            verbose=not args.quiet
        )
        
        # Save result to file
        result.save_to_file(str(output_path))
        
        # Print transcript to console
        if not args.quiet:
            service.print_transcript(result, show_timestamps=not args.no_timestamps)
        
        print(f"\n✓ Transcription complete! Output saved to: {output_path}")
        
    except KeyboardInterrupt:
        print("\n\nTranscription interrupted by user", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nError during transcription: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
