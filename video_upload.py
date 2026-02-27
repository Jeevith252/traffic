import cv2
from fast_alpr import ALPR
import os

# Ask user for video file
video_path = input("Enter full video file path: ")

if not os.path.exists(video_path):
    print("❌ File not found!")
    exit()

# Initialize ALPR
alpr = ALPR()

cap = cv2.VideoCapture(video_path)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Save output
output_name = "processed_video.mp4"
out = cv2.VideoWriter(
    output_name,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

print("🚀 Processing video...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = alpr.predict(frame)

    for result in results:
        box = result.detection.bounding_box
        text = result.ocr.text

        cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), (0,255,0), 2)
        cv2.putText(frame, text, (box.x1, box.y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    out.write(frame)

cap.release()
out.release()

print("✅ Done! Saved as processed_video.mp4")