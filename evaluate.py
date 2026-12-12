from pathlib import Path

from core import (
        face_embeddings,
        identify,
        image_extensions,
        load_known_people,
        read_image,
)

test_dir = Path("test_photos")
stranger_folder = "strangers"
thresholds = [0.25, 0.30, 0.363, 0.40, 0.45, 0.50]

known = load_known_people()

samples = []
skipped = 0
for folder in sorted(test_dir.iterdir()):
        if not folder.is_dir():
                continue
        truth = None if folder.name == stranger_folder else folder.name
        for photo in sorted(folder.iterdir()):
                if photo.suffix.lower() not in image_extensions:
                        continue
                image = read_image(photo)
                embeddings = face_embeddings(image) if image is not None else []
                if len(embeddings) != 1:
                        skipped += 1
                        print(f"skipped {photo} ({len(embeddings)} faces)")
                        continue
                name, score = identify(embeddings[0], known, threshold=-1.0)
                samples.append((truth, name, score))

print(f"Photos used: {len(samples)} (skipped {skipped}: not exactly one face)")
print(f"{'threshold':>9} {'correct':>8} {'wrong person':>13} {'missed':>7} {'false match':>12}")
for threshold in thresholds:
        correct = wrong = missed = false_match = 0
        for truth, name, score in samples:
                predicted = name if score >= threshold else None
                if truth is None:
                        if predicted is None:
                                correct += 1
                        else:
                                false_match += 1
                elif predicted is None:
                        missed += 1
                elif predicted == truth:
                        correct += 1
                else:
                        wrong += 1
        print(f"{threshold:>9} {correct:>8} {wrong:>13} {missed:>7} {false_match:>12}")
