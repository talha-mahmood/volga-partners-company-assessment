"""
Setup and Installation Script
Helps verify dependencies and setup
"""

import sys
import subprocess
import platform


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_ffmpeg():
    """Check if FFmpeg is installed"""
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"✓ FFmpeg found: {version_line}")
            return True
    except FileNotFoundError:
        pass
    
    print("❌ FFmpeg not found")
    print("   Please install FFmpeg:")
    if platform.system() == 'Windows':
        print("   - Using Chocolatey: choco install ffmpeg")
        print("   - Or download from: https://ffmpeg.org/download.html")
    elif platform.system() == 'Darwin':
        print("   - Using Homebrew: brew install ffmpeg")
    else:
        print("   - Using apt: sudo apt install ffmpeg")
    return False


def install_dependencies():
    """Install Python dependencies"""
    print("\nInstalling Python dependencies...")
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False


def download_whisper_model():
    """Pre-download Whisper model"""
    print("\nDownloading Whisper model (this may take a few minutes)...")
    try:
        import whisper
        model = whisper.load_model("base")
        print("✓ Whisper 'base' model downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to download model: {e}")
        return False


def main():
    """Main setup routine"""
    print("=" * 60)
    print("Audio Transcription Pipeline - Setup")
    print("=" * 60)
    print()
    
    # Check Python
    if not check_python_version():
        sys.exit(1)
    
    # Check FFmpeg
    ffmpeg_ok = check_ffmpeg()
    
    # Install dependencies
    print("\nDo you want to install Python dependencies? (y/n): ", end='')
    response = input().strip().lower()
    if response == 'y':
        deps_ok = install_dependencies()
    else:
        print("Skipping dependency installation")
        deps_ok = True
    
    # Download model
    if deps_ok:
        print("\nDo you want to pre-download the Whisper model? (y/n): ", end='')
        response = input().strip().lower()
        if response == 'y':
            download_whisper_model()
    
    # Summary
    print("\n" + "=" * 60)
    print("Setup Summary")
    print("=" * 60)
    print(f"Python:       {'✓' if check_python_version() else '❌'}")
    print(f"FFmpeg:       {'✓' if ffmpeg_ok else '❌'}")
    print(f"Dependencies: {'✓' if deps_ok else '❌'}")
    print()
    
    if ffmpeg_ok and deps_ok:
        print("✓ Setup complete! You can now run:")
        print("  python main.py your_audio_file.mp3")
    else:
        print("❌ Setup incomplete. Please resolve the issues above.")
    
    print("=" * 60)


if __name__ == '__main__':
    main()
