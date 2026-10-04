from pathlib import Path

import cv2
import numpy as np

people_dir = Path("people")
image_extensions = {".jpg", ".jpeg", ".png"}

_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def clean_name(raw):
	name = "".join(c for c in raw if c.isalpha() or c in " -'").strip()
	return " ".join(name.split())

def count_faces(data):
	array = np.frombuffer(data, dtype=np.uint8)
	image = cv2.imdecode(array, cv2.IMREAD_COLOR)
	if image is None:
		return None
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	faces = _detector.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (60,60))
	return len(faces)

def add_photo(name, filename, data):
	faces = count_faces(data)
	if faces is None:
		return False, "couldn't open this image."
	if faces == 0:
		return False, "no face found. Try a clearer, front-facing photo."
	if faces > 1:
		return False, f"{faces} faces found. Use a photo of {name} alone."
	person_dir = people_dir / name
	person_dir.mkdir(parents=True, exist_ok=True)
	number = len(list(person_dir.iterdir())) + 1
	suffix = Path(filename).suffix.lower()
	(person_dir / f"{number}{suffix}").write_bytes(data)
	return True, "added."

def list_people():
	if not people_dir.exists():
		return{}
	result = {}
	for d in sorted(people_dir.iterdir()):
    		if d.is_dir():
        		result[d.name] = len(list(d.iterdir()))
	return result
