"""Split an audio file into segments for Gemini Embedding 2 (80s max per chunk)."""

import os
import subprocess


def get_duration(audio_path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", audio_path],
        capture_output=True, text=True
    )
    return float(result.stdout.strip())


def chunk_audio(
    input_path: str,
    output_dir: str = "assets/audio",
    segment_duration: int = 60,
    overlap: int = 10,
) -> list[str]:
    """Split audio into overlapping segments under 80s each.

    MP3 and WAV inputs are stream-copied to preserve quality.
    Other formats (m4a, ogg, flac) are re-encoded to MP3.
    """
    os.makedirs(output_dir, exist_ok=True)
    duration = get_duration(input_path)

    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".wav":
        out_ext = ".wav"
        codec_args = ["-c", "copy"]
    elif ext == ".mp3":
        out_ext = ".mp3"
        codec_args = ["-c", "copy"]
    else:
        # Re-encode unsupported formats (m4a, ogg, flac, etc.) to mp3
        out_ext = ".mp3"
        codec_args = ["-acodec", "libmp3lame", "-q:a", "2"]

    chunks = []
    start = 0
    index = 0

    while start < duration:
        chunk_path = os.path.join(output_dir, f"chunk_{index:03d}{out_ext}")
        cmd = [
            "ffmpeg", "-y", "-ss", str(start), "-t", str(segment_duration),
            "-i", input_path,
        ] + codec_args + [chunk_path]
        subprocess.run(cmd, capture_output=True)
        chunks.append(chunk_path)
        print(f"Created {chunk_path} (start={start}s)")
        start += segment_duration - overlap
        index += 1

    return chunks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python audio_chunker.py <audio_file>")
        sys.exit(1)
    audio_file = sys.argv[1]
    print(f"Chunking {audio_file}...")
    chunk_paths = chunk_audio(audio_file)
    print(f"\nCreated {len(chunk_paths)} chunks.")
