import sys

from core import face_embeddings, identify, load_known_people, read_image

if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 check_match.py path/to/photo.jpg")

image = read_image(sys.argv[1])
if image is None:
        raise SystemExit("Couldn't open that image.")

known = load_known_people()
print("Known people:", {name: len(refs) for name, refs in known.items()})

embeddings = face_embeddings(image)
if not embeddings:
        print("No faces found.")
for i, embedding in enumerate(embeddings, 1):
        name, score = identify(embedding, known)
        print(f"Face {i}: {name or 'unknown'} (score {score:.2f})")
