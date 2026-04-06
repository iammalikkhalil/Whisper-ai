import os
from faster_whisper import WhisperModel

# ===== CONFIG =====
INPUT_FOLDER = "input"
OUTPUT_FOLDER = "output"
MODEL_SIZE = "medium"   # best for your machine

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load model (CPU optimized)
model = WhisperModel(
    MODEL_SIZE,
    compute_type="int8"
)

# Supported formats
SUPPORTED_EXT = (".mp4", ".mp3", ".wav", ".mkv", ".aac")

print("🚀 Starting transcription...\n")

for file_name in os.listdir(INPUT_FOLDER):
    if file_name.lower().endswith(SUPPORTED_EXT):

        input_path = os.path.join(INPUT_FOLDER, file_name)
        output_file = os.path.splitext(file_name)[0] + ".txt"
        output_path = os.path.join(OUTPUT_FOLDER, output_file)

        print(f"\n📂 Processing: {file_name}")

        # Transcribe
        segments, info = model.transcribe(
            input_path,
            language="ur",
            beam_size=5
        )

        # Write output
        with open(output_path, "w", encoding="utf-8") as f:
            for segment in segments:
                # Console log (your requirement)
                print(f"{segment.start:.2f}s -> {segment.text}")

                # Save to file
                f.write(segment.text + "\n")

        print(f"✅ Saved: {output_file}")

print("\n🎉 All files processed successfully!")