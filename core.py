from pathlib import Path

import cv2
import numpy as np

people_dir = Path("people")
image_extensions = {".jpg", ".jpeg", ".png"}

model_path = Path("models/face_detection_yunet_2023mar.onnx")
max_side = 1280

if not model_path.exists():
	raise FileNotFoundError(
		f"Missing {model_path}. See the README for the download command."
	)
_detector = cv2.FaceDetectorYN.create(
	str(model_path), "", (320,320), 0.7, 0.3, 5000
)

#scalling big photos down so detection is fast
def _shrink(image):
	height, width = image.shape[:2]
	scale =max_side / max(height,width)
	if scale < 1:
		image = cv2.resize(
			image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
		)
	return image

def detect_faces(image):
	height, width = image.shape[:2]
	_detector.setInputSize((width, height))
	_, faces = _detector.detect(image)
	return [] if faces is None else faces

def clean_name(raw):
	name = "".join(c for c in raw if c.isalpha() or c in " -'").strip()
	return " ".join(name.split())

def count_faces(data):
	array = np.frombuffer(data, dtype=np.uint8)
	image = cv2.imdecode(array, cv2.IMREAD_COLOR)
	if image is None:
		return None
	return len(detect_faces(_shrink(image)))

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
