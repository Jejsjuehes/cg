import cv2
import numpy as np
import subprocess
import os
import shutil

# Input / Output paths
input_video = "lv_7517280242801642805_20250909152056.mp4"
temp_video = "temp_enhanced.mp4"
output_video = "enhanced_1080p.mp4"

# Check input exists
if not os.path.exists(input_video):
    raise FileNotFoundError(f"❌ Input video not found: {input_video}")

# Video capture
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    raise RuntimeError("❌ Could not open video. Check codec or path.")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = 1920  # Full HD width
frame_height = 1080  # Full HD height

# Video writer (temporary video without audio)
fourcc = cv2.VideoWriter_fourcc(*'avc1')  # safer codec for mp4
out = cv2.VideoWriter(temp_video, fourcc, fps, (frame_width, frame_height))

print("🔄 Processing video... This may take time.")

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize to 1080p
    frame = cv2.resize(frame, (frame_width, frame_height), interpolation=cv2.INTER_CUBIC)

    # Denoise
    frame = cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)

    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    frame = cv2.filter2D(frame, -1, kernel)

    # Brightness/Contrast adjustment
    alpha = 1.2  # contrast
    beta = 15    # brightness
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    # Color boost (saturation)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype("float32")
    h, s, v = cv2.split(hsv)
    s = np.clip(s * 1.2, 0, 255)  # boost saturation
    hsv = cv2.merge([h, s, v])
    frame = cv2.cvtColor(np.uint8(hsv), cv2.COLOR_HSV2BGR)

    # Write enhanced frame
    out.write(frame)

    frame_count += 1
    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
out.release()

print("✅ Video frames enhanced and saved to:", temp_video)

# Check if ffmpeg is installed
ffmpeg_installed = shutil.which("ffmpeg") is not None

if ffmpeg_installed:
    print("🎵 Merging original audio with enhanced video...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", temp_video,
        "-i", input_video,
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
        output_video
    ])
    print(f"🎉 Done! Final video saved as {output_video}")
    os.remove(temp_video)  # clean temp file
else:
    print("⚠️ FFmpeg not installed. Keeping enhanced video without audio.")
    os.rename(temp_video, output_video)
    print(f"🎉 Done! Final video saved as {output_video} (no audio)")
