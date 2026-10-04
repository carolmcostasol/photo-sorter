from pathlib import Path
import cv2

photo_path = Path("photos/test.jpg")

image = cv2.imread(str(photo_path))
if image is None:
	print("Was not able to open the picture. Please check the path or file name.")
	raise SystemExit

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

detector = cv2.CascadeClassifier(
	cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
	)

faces = detector.detectMultiScale(
	gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
	)

print(f"Found {len(faces)} face(s)")

for (x, y, w, h) in faces:
	cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 3)

Path ("output").mkdir(exist_ok=True)
cv2.imwrite("output/test_boxes.jpg", image)
print("Saved output/test_boxes.jpg")
