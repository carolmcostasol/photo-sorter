from pathlib import Path
import shutil
import cv2

people_dir = Path("people")
image_extensions = {".jpg", ".jpeg" ".png"}

detector = cv2.CascadeClassifier(
	cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
#how many faces in a photo
def count_faces(image_path):
	image = cv2.imread(str(image_path))
	if image is None:
		return None
	gray = cv2.cvtColot(image, cv2.COLOR_BRG2GRAY)
	faces = detector.detectMultiScale(
		gray, scaleFactor = 1.1, minNeighbors=5, minSize=(60, 60)
	)
	return len(faces)

#how many faces to be detected (input from user)
def ask_number_faces(prompt):
	while True:
		text = input(prompt).strip()
		if text.isdigit() and int(text) > 0:
			return int(text)
		print("Please enter a whole number greater than 0.")

#what is their  name?
def ask_name(index):
	while True:
		raw = input(f"\nName of person {index}: ")
		name = "".join(c for c in raw if c.isalpha() or c in " '").strip()
		if name:
			return name
		print("Plase enter a name (letters, spaces, apostrophes).")


def enroll_person(index):
	name = ask_name(index)
	person_dir = people_dir / name
	person_dir.mkdir(parents=True, exist_ok=True)
	while True:
		path_text = input(
			f" Path to a photo of {name} (press Enter when doe): ").strip().strip("'\"")
		if not path_text:
			saved = len(list(person_dir.iterdir()))
			if saved == 0:
				print(" Add at least one photo first.")
				continue
			print(f" Saved {saved} photo(s) for {name}.")
			return
		photo = Path(path_text).expanduser()
		if not photo.is_file() or photo.suffix.lower() not in image_extensions:
			print(" That isn't a .jpg/ .jpeg/ .png file I can find. Try again.")
			continue
		faces = count_faces(photo)
		if faces is None:
			print(" Couldn't open that image.")
		elif faces == 0:
			print(" No face found. Try a clearer, front-facing photo.")
		elif faces > 1:
			print(f" Found {faces} faces. Use a photo with only {name} in it")
		else:
			number = len(list(person_dir.iterdir())) + 1
			shutil.copy2(photo, person_dir / f"{number}{photo.suffix.lower()}")
			print(" Photo added.")

def main():
	print(">>>>>>>> Photo Sorter: add people <<<<<<<<<")
	total = ask_number_faces("How many people do you want to add? ")
	for i in range(1, total +1):
		enroll_person(i)
	print(f"\nDone. Your people are saved in the '{people_dir}' folder.")

if __name__ == "__main__":
	main()
