import sys
from pathlib import Path

from core import (
        face_embeddings,
        identify,
        image_extensions,
        load_known_people,
        read_image,
)

test_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_photos")
stranger_folder = "strangers"
thresholds = [0.25, 0.30, 0.363, 0.40, 0.45, 0.50]
report_threshold = 0.40

known = load_known_people()

samples = []
skipped = []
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
                        skipped.append((photo, len(embeddings)))
                        continue
                name, score = identify(embeddings[0], known, threshold=-1.0)
                samples.append((photo, truth, name, score))

leaks = [photo for photo, truth, name, score in samples if score > 0.99]
if leaks:
        print(f"WARNING: {len(leaks)} test photos score above 0.99, so they are probably also reference photos:")
        for photo in leaks:
                print(f"  {photo}")
def outcome(truth, name, score, threshold):
        predicted = name if score >= threshold else None
        if truth is None:
                return "correct" if predicted is None else "false match"
        if predicted is None:
                return "missed"
        return "correct" if predicted == truth else "wrong person"


print(f"Test folder: {test_dir}")
print(f"Photos used: {len(samples)} (skipped {len(skipped)}: not exactly one face)")
print(f"  of which {sum(1 for s in samples if s[1] is None)} are strangers")

for photo, faces in skipped:
        print(f"  skipped {photo} ({faces} faces)")

print()
print(f"{'threshold':>9} {'correct':>8} {'wrong person':>13} {'missed':>7} {'false match':>12}")
for threshold in thresholds:
        counts = {"correct": 0, "wrong person": 0, "missed": 0, "false match": 0}
        for photo, truth, name, score in samples:
                counts[outcome(truth, name, score, threshold)] += 1
        print(
                f"{threshold:>9} {counts['correct']:>8} {counts['wrong person']:>13} "
                f"{counts['missed']:>7} {counts['false match']:>12}"
        )

print(f"\nPhotos that were not correct at threshold {report_threshold}:")
for photo, truth, name, score in samples:
        result = outcome(truth, name, score, report_threshold)
        if result != "correct":
                print(f"  {result}: {photo} (truth: {truth or 'stranger'}, best guess: {name}, score {score:.2f})")
