import cv2
import os
import csv
from datetime import datetime
from ultralytics import YOLO
from fast_alpr import ALPR


print("🚀 Loading Models...")

vehicle_model = YOLO("yolov8n.pt")
helmet_model = YOLO("helmet.pt")
alpr = ALPR()

print("✅ Models Loaded Successfully")
print("Helmet Model Classes:", helmet_model.names)

# Create folder
if not os.path.exists("violations"):
    os.makedirs("violations")

# CSV
csv_file = open("violations.csv", mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Timestamp", "Plate", "Violation Type"])

video_path = input("Enter full video path: ")
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error opening video")
    exit()

violation_count = 0
detected_plates = set()
last_violation_time = 0
cooldown_seconds = 3

print("🎬 Processing Started... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    vehicle_results = vehicle_model(frame, verbose=False)[0]
    helmet_results = helmet_model(frame, conf=0.25, verbose=False)[0]

    motorcycles = []
    helmet_boxes = []

    # ===== Detect Motorcycles =====
    for box in vehicle_results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = vehicle_model.names[cls]

        if label == "motorcycle" and conf > 0.5:
            motorcycles.append((x1, y1, x2, y2))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Motorcycle",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

    # ===== Detect Helmets =====
    for box in helmet_results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = helmet_model.names[cls].lower()

        helmet_boxes.append((x1, y1, x2, y2, label))

        # Draw helmet detections
        if "helmet" in label and "no" not in label:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label.upper(),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

    # ===== Smart Violation Logic =====
    for (mx1, my1, mx2, my2) in motorcycles:

        helmet_found = False

        # Check if helmet overlaps motorcycle
        for (hx1, hy1, hx2, hy2, hlabel) in helmet_boxes:

            if hx1 < mx2 and hx2 > mx1 and hy1 < my2 and hy2 > my1:
                if "helmet" in hlabel and "no" not in hlabel:
                    helmet_found = True

        # If no helmet detected for that motorcycle
        if not helmet_found:

            current_time_sec = datetime.now().timestamp()

            if current_time_sec - last_violation_time > cooldown_seconds:

                violation_count += 1
                last_violation_time = current_time_sec

                cv2.rectangle(frame, (mx1, my1), (mx2, my2), (0, 0, 255), 3)
                cv2.putText(frame, "NO HELMET VIOLATION",
                            (mx1, my1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

                # Crop only motorcycle region
                bike_crop = frame[my1:my2, mx1:mx2]

                # Run ALPR only on violated vehicle
                alpr_results = alpr.predict(bike_crop)

                alpr_results = alpr.predict(bike_crop)

                for r in alpr_results:
                    plate = r.ocr.text.strip()
                    bbox = r.detection.bounding_box

                    # Convert crop coordinates → full frame coordinates
                    plate_x1 = mx1 + bbox.x1
                    plate_y1 = my1 + bbox.y1
                    plate_x2 = mx1 + bbox.x2
                    plate_y2 = my1 + bbox.y2

                    # Draw plate bounding box
                    cv2.rectangle(frame,
                                (plate_x1, plate_y1),
                                (plate_x2, plate_y2),
                                (255, 255, 0), 2)

                    # Put plate text above plate
                    cv2.putText(frame,
                                f"Plate: {plate}",
                                (plate_x1, plate_y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 0),
                                2)

                    # Duplicate filtering
                    if plate not in detected_plates:
                        detected_plates.add(plate)
                        violation_count += 1

                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                        filename = f"violations/{plate}_NO_HELMET_{timestamp}.jpg"
                        cv2.imwrite(filename, frame)

                        csv_writer.writerow([timestamp, plate, "NO HELMET"])

    # ===== Header =====
    cv2.rectangle(frame, (0, 0), (700, 110), (0, 0, 0), -1)

    cv2.putText(frame, "AI TRAFFIC VIOLATION DETECTION SYSTEM",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Total Violations: {violation_count}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

    current_time_display = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    cv2.putText(frame, f"Time: {current_time_display}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    
    cv2.putText(frame, f"Unique Violators: {len(detected_plates)}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2)

    cv2.imshow("Traffic Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()

print("✅ Processing Completed")