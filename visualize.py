import cv2
from fast_alpr import ALPR

alpr = ALPR()

image_path = "assets/test_image.png"
frame = cv2.imread(image_path)

results = alpr.predict(frame)

# Draw bounding boxes
for result in results:
    box = result.detection.bounding_box
    text = result.ocr.text
    
    cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), (0,255,0), 2)
    cv2.putText(frame, text, (box.x1, box.y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

cv2.imshow("ALPR Result", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()