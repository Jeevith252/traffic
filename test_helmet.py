from ultralytics import YOLO
import cv2

model = YOLO("helmet.pt")

img = cv2.imread("helmet.mp4")  # use a single frame screenshot instead

results = model(img)
results[0].show()