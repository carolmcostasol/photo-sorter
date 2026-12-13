import io
import zipfile
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
import cv2
import numpy as np
import json
import mimetypes
import os
import re
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

load_dotenv()
register_heif_opener()

people_dir = Path("people")
emails_file = people_dir / "emails.json"
max_email_bytes = 20 * 1024 * 1024
image_extensions = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

model_path = Path("models/face_detection_yunet_2023mar.onnx")
max_side = 1280
recognizer_path = Path("models/face_recognition_sface_2021dec.onnx")
match_threshold = 0.4
output_dir = Path("output")
unmatched_folder = "unmatched"
no_faces_folder = "no_faces"
unreadable_folder = "unreadable"

if not model_path.exists():
        raise FileNotFoundError(
                f"Missing {model_path}. See the README for the download command."
        )
_detector = cv2.FaceDetectorYN.create(
        str(model_path), "", (320,320), 0.7, 0.3, 5000
)

if not recognizer_path.exists():
        raise FileNotFoundError(
                f"Missing {recognizer_path}. See the README for the download command."
        )
_recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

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

def _decode_with_pillow(data):
        """Fallback for formats OpenCV can't read, like HEIC."""
        try:
                picture = Image.open(io.BytesIO(data))
                picture = ImageOps.exif_transpose(picture).convert("RGB")
        except Exception:
                return None
        return cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)

def decode_image(data):
        """Turn uploaded bytes into a shrunk image, or None if unreadable."""
        array = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
                image = _decode_with_pillow(data)
        return None if image is None else _shrink(image)

def count_faces(data):
        image = decode_image(data)
        if image is None:
                return None
        return len(detect_faces(image))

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

def read_image(path):
        """Open an image file and shrink it. Returns None if unreadable."""
        try:
                data = Path(path).read_bytes()
        except OSError:
                return None
        return decode_image(data)

def face_embeddings(image):
        """Return one embedding for every face found in the image."""
        embeddings = []
        for face in detect_faces(image):
                aligned = _recognizer.alignCrop(image, face)
                embeddings.append(_recognizer.feature(aligned))
        return embeddings


def load_known_people():
        """Return {name: [embedding, ...]} built from the photos in people/."""
        known = {}
        if not people_dir.exists():
                return known
        for person in sorted(people_dir.iterdir()):
                if not person.is_dir():
                        continue
                embeddings = []
                for photo in person.iterdir():
                        if photo.suffix.lower() not in image_extensions:
                                continue
                        image = read_image(photo)
                        if image is None:
                                continue
                        found = face_embeddings(image)
                        if len(found) == 1:
                                embeddings.append(found[0])
                if embeddings:
                        known[person.name] = embeddings
        return known

def identify(embedding, known, threshold=None):
        """Return (name, score) for the best match, or (None, score) if too weak."""
        if threshold is None:
                threshold = match_threshold
        best_name, best_score = None, -1.0
        for name, references in known.items():
                for reference in references:
                        score = _recognizer.match(
                                embedding, reference, cv2.FaceRecognizerSF_FR_COSINE
                        )
                        if score > best_score:
                                best_name, best_score = name, score
        if best_score < threshold:
                return None, best_score
        return best_name, best_score

def _unique_path(folder, filename):
        """Return a path in the folder that doesn't overwrite an existing file."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        stem, suffix = Path(filename).stem, Path(filename).suffix
        counter = 1
        while path.exists():
                path = folder / f"{stem}_{counter}{suffix}"
                counter += 1
        return path


def sort_photo(filename, data, known, run_dir):
        """Save a photo into the folder of each person in it. Returns the folders used."""
        filename = Path(filename).name
        image = decode_image(data)

        if image is None:
                folders = [unreadable_folder]
        else:
                embeddings = face_embeddings(image)
                if not embeddings:
                        folders = [no_faces_folder]
                else:
                        names = {identify(e, known)[0] for e in embeddings}
                        names.discard(None)
                        folders = sorted(names) or [unmatched_folder]

        for folder in folders:
                _unique_path(run_dir / folder, filename).write_bytes(data)
        return folders


def new_run_dir():
        run_dir = output_dir / datetime.now().strftime("%Y-%m-%d_%H%M%S")
        run_dir.mkdir(parents=True)
        return run_dir


def zip_folder(folder):
        """Return the bytes of a zip file holding everything in the folder."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
                for file in sorted(folder.iterdir()):
                        archive.write(file, arcname=file.name)
        return buffer.getvalue()

def is_valid_email(address):
        """Rough check that the text looks like name@site.tld."""
        return re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", address.strip()) is not None


def _load_emails():
        if not emails_file.exists():
                return {}
        return json.loads(emails_file.read_text())


def save_email(name, address):
        people_dir.mkdir(exist_ok=True)
        emails = _load_emails()
        emails[name] = address.strip()
        emails_file.write_text(json.dumps(emails, indent=2))


def get_email(name):
        return _load_emails().get(name)


def _batches(files, limit):
        """Group files into lists whose total size stays under the limit."""
        batches, batch, size = [], [], 0
        for file in files:
                file_size = file.stat().st_size
                if batch and size + file_size > limit:
                        batches.append(batch)
                        batch, size = [], 0
                batch.append(file)
                size += file_size
        if batch:
                batches.append(batch)
        return batches


def send_photos(name, folder):
        """Email every photo in the folder to the person. Returns (ok, message)."""
        address = get_email(name)
        if not address:
                return False, "no email address on file."
        sender = os.environ.get("EMAIL_ADDRESS")
        password = os.environ.get("EMAIL_PASSWORD")
        host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        if not sender or not password:
                return False, "email isn't set up (see the README)."

        files = sorted(f for f in folder.iterdir() if f.is_file())
        if not files:
                return False, "no photos to send."
        batches = _batches(files, max_email_bytes)

        try:
                with smtplib.SMTP_SSL(host, 465) as server:
                        server.login(sender, password)
                        for number, batch in enumerate(batches, 1):
                                message = EmailMessage()
                                message["From"] = sender
                                message["To"] = address
                                message["Subject"] = f"Your photos ({number} of {len(batches)})"
                                message.set_content(
                                        f"Hi {name.split()[0]}, here are your photos "
                                        f"({len(batch)} attached)."
                                )
                                for file in batch:
                                        mime = mimetypes.guess_type(file.name)[0]
                                        maintype, subtype = (mime or "application/octet-stream").split("/")
                                        message.add_attachment(
                                                file.read_bytes(),
                                                maintype=maintype,
                                                subtype=subtype,
                                                filename=file.name,
                                        )
                                server.send_message(message)
        except (smtplib.SMTPException, OSError) as error:
                return False, f"couldn't send: {error}"
        return True, f"sent {len(files)} photo(s) in {len(batches)} email(s) to {address}."
