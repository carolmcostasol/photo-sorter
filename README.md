# Photo Sorter

Upload a batch of event photos and the app sorts them into one folder per
person using face recognition. Each person gets a zip of every photo they
appear in, and (optionally) can be emailed their photos after you review them.
Photos with unknown faces, no faces, or unreadable files are kept in separate
folders so nothing gets lost.

Built with Python, OpenCV (YuNet for detection, SFace for recognition),
Pillow/pillow-heif (HEIC support) and Streamlit.

![Photo Sorter app screenshot](docs/screenshot.png)

## Features

- Enroll people with a name and one or more reference photos (plus an
  optional email address, saved only with their consent)
- Drag and drop a whole batch of event photos (JPG, PNG, HEIC/HEIF)
- Detects every face in each photo, so group photos are copied into the
  folder of **each** recognized person
- Never modifies your photos: the original file is copied byte for byte
- Download one zip per person, or email each person their photos after you
  have reviewed the results
- Leftovers are kept: `unmatched` (a face was found but nobody enrolled
  matched), `no_faces`, and `unreadable`
- Accuracy evaluation script, command-line match checker, and automated tests

## Why I built it

I take a lot of photos at events with my digital cameras, and sending each
person their pictures by hand took far too long. This automates the sorting
and delivery. It was also a way to learn computer vision properly: I measured
the results, changed my approach when something didn't work, and documented
the trade-offs.

## Who it's for

Anyone who photographs events and has to get the right pictures to the right
people: student organizations, social clubs, and small teams or businesses
that run socials and mixers. I'm planning to pilot it with a student
organization at my university that hosts frequent events. Members would
opt in by enrolling and agreeing to receive their photos.

## How it works

1. **Enroll.** For each person you upload one or more clear photos with exactly
   one face each, plus their name. Photos with zero or several faces are
   rejected at upload.
2. **Detect.** YuNet (a small neural-network face detector that ships with
   OpenCV) finds every face in an image and also returns five facial landmarks
   (eyes, nose, mouth corners).
3. **Embed.** The landmarks are used to align and crop each face, and SFace
   turns it into a numerical embedding (a "fingerprint" of the face).
4. **Match.** Each face's embedding is compared with every reference embedding
   using cosine similarity. The best score decides who it is, and if the best
   score is below the threshold (0.40) the face counts as unknown.
5. **File.** The original photo is copied into the folder of each person
   recognized in it. Photos with no recognized person go to `unmatched`.
6. **Review and send.** Results appear as per-person zip downloads. Emailing
   is a separate, manual step per person, so a wrong match can be caught
   before it is sent.

Photos are shrunk to at most 1,280 pixels on the longest side for detection
and recognition (the saved originals are untouched). HEIC files are decoded
with Pillow and rotated according to their EXIF orientation.

Each sorting run is saved in `output/<date_time>/`, with one subfolder per
person.

## Results

I wrote `evaluate.py` to measure accuracy at different match thresholds. The
test used photos of the enrolled people that were **not** used as reference
photos, plus photos of strangers who were not enrolled. Only photos with
exactly one face were scored.

- **Photos scored:** 49 (17 more were skipped because the detector found zero
  or several faces)
- **Enrolled people in the test:** 5 people
- **Stranger photos:** 13 strangers

| Threshold | Correct | Wrong person | Missed | False match |
|-----------|---------|--------------|--------|-------------|
| 0.25      | 48      | 1            | 0      | 0           |
| 0.30      | 48      | 1            | 0      | 0           |
| 0.363     | 48      | 1            | 0      | 0           |
| **0.40**  | 46      | 0            | 3      | 0           |
| 0.45      | 46      | 0            | 3      | 0           |
| 0.50      | 42      | 0            | 7      | 0           |

- **Correct:** the right person was identified, or a stranger was correctly
  left unknown.
- **Wrong person:** an enrolled person was labeled as a different enrolled
  person.
- **Missed:** an enrolled person was labeled unknown (the photo goes to
  `unmatched` for manual review).
- **False match:** a stranger was labeled as an enrolled person.

**Chosen threshold: 0.40.** A wrong-person match sends someone another
person's photo, which is worse than a miss, so I picked the lowest threshold
with no wrong-person or false matches and accept that a few photos end up in
`unmatched` to review by hand. OpenCV's documented default for SFace is 0.363,
which gave one wrong-person match on my photos.

**Caveats:** this is a small test. The threshold was chosen and measured on the
same 49 photos, so the numbers are probably optimistic, and no errors in 49
photos does not mean the true error rate is zero. The test covers
single-face photos only. Group photos use the same per-face matching but were
not measured separately (they were only spot-checked by hand).

## How it was built (iterations)

1. **Face detection: Haar cascade, then YuNet.** I started with OpenCV's
   built-in Haar cascade because it needs no extra files. It failed to detect
   a face in a clear photo where the person's head was tilted in harsh
   sunlight, and OpenCV 5 moved the Haar detector out of the main package. I
   switched to YuNet, a neural-network detector that copes better with tilt and
   lighting and also provides the landmarks used to align faces for
   recognition. (I did not benchmark the two detectors against each other.)
2. **Recognition: staying inside OpenCV.** I considered dlib-based
   `face_recognition` and InsightFace, and chose OpenCV's SFace. It needs no
   extra libraries or compiler builds, is lighter to run on small devices, and
   keeps the whole project on one main dependency, at some cost in accuracy on
   hard photos.
3. **Choosing the threshold with data.** I started from the documented 0.363,
   then wrote `evaluate.py` to compare thresholds on labeled photos and
   settled on 0.40 (see Results).
4. **Version pinning.** OpenCV 5 broke the original code, so
   `requirements.txt` pins the version the project was tested with.
5. **Architecture.** All logic lives in `core.py` and the interface in
   `app.py`, so the same code is shared by the web app, the command-line tools,
   and the tests. HEIC support is a fallback decoder, so JPEG and PNG still go
   through OpenCV.
6. **Reference photos matter.** A photo with the head turned and tilted down,
   partly in shadow, scored only 0.19 against an enrolled person's single
   reference photo. Adding four more reference photos with different angles
   raised it to just 0.22, still far below the threshold, so it correctly
   stays in `unmatched` rather than lowering the threshold and risking wrong
   matches.

## Setup

Developed on Ubuntu (WSL) with Python 3.14. Other recent Python 3 versions
should work but haven't been tested.

```bash
git clone <your repo url>
cd photo-sorter
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

Download the two model files (they are not stored in this repo):

```bash
mkdir -p models
wget -O models/face_detection_yunet_2023mar.onnx "https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx?raw=true"
wget -O models/face_recognition_sface_2021dec.onnx "https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx?raw=true"
```

The app stops at startup with a clear message if either file is missing.

## Usage

### Web app

```bash
source venv/bin/activate
streamlit run app.py
```

Open the address it prints (usually http://localhost:8501), then:

1. **Add a person:** enter their name, upload one or more clear photos with one
   face each, and optionally add an email address. Giving an email requires
   ticking the consent box. Adding 3 to 5 reference photos with different
   angles and lighting improves matching.
2. **Sort event photos:** upload a batch and click "Sort photos". Download each
   person's zip from the Results list.
3. **Send by email (optional):** after reviewing the folders, click the button
   for each person you want to email.

### Email setup (optional)

Photos are sent from an account you control, to the addresses people gave when
they enrolled. Nobody else's password is ever needed. Copy the template and
fill in your own sending account:

```bash
cp .env.example .env
```

```
EMAIL_ADDRESS=youraddress@gmail.com
EMAIL_PASSWORD=your-app-password
SMTP_HOST=smtp.gmail.com
```

Use an **app password** (a separate password for programs), not your normal
password. `.env` is git-ignored. Large sets of photos are split into several
emails of at most 20 MB each, and HEIC attachments may not open on every
device.

### Command-line tools

Check what the recognizer thinks of a single photo (prints each face's best
match and score):

```bash
python3 check_match.py path/to/photo.jpg
```

Run the automated tests:

```bash
python3 -m pytest
```

### Reproducing the accuracy evaluation

Create a `test_photos/` folder with one subfolder per enrolled person (named
exactly like their folder in `people/`) containing photos that were **not**
used for enrollment, plus a `strangers/` subfolder with photos of people who
are not enrolled. Then run:

```bash
python3 evaluate.py
```

It prints the table above and lists every photo that was skipped or got a
wrong result at the chosen threshold. Pass a folder name to test a different
set: `python3 evaluate.py other_test_folder`.

## Project structure

```
core.py          detection, recognition, sorting, zipping and email logic (no UI code)
app.py           Streamlit interface
check_match.py   command-line tool to test recognition on a single photo
evaluate.py      measures accuracy across thresholds
tests/           automated tests
.env.example     template for email settings
requirements.txt pinned dependencies
```

Git-ignored (never committed): `people/`, `photos/`, `output/`,
`test_photos*/`, `models/`, `venv/`, `.env`.

## Limitations

- **Look-alikes can score above the default threshold.** In my test, one
  person's photo scored 0.38 against a different enrolled person, which would
  have been a wrong match at OpenCV's default of 0.363 but not at 0.40.
- **Hard photos get missed.** Strongly turned or tilted faces, heavy shadow,
  motion blur, sunglasses, and partial faces often score below the threshold
  and land in `unmatched`. That is by design, since lowering the threshold would
  cause wrong matches.
- **Small faces in big group shots.** Photos are shrunk to 1,280 pixels before
  detection, so very small faces can be missed.
- **A wrong match sends a photo to the wrong person**, and an email can't be
  unsent. That is why sending is a manual step after review.
- **Accuracy can differ between groups of people** because of the data face
  models are trained on. Test it on your own group before relying on it.
- **Small evaluation:** single-face photos only, and the threshold was tuned
  and tested on the same photos (see Results).
- **Everything runs in memory per batch**, so very large batches (thousands of
  photos) may be slow or use a lot of memory.
- **People who look alike**, such as relatives, are the most likely to be
  confused with each other.
- HEIC photos are sorted as HEIC files (originals are copied unchanged), and
  some recipients can't open HEIC.

## Privacy and consent

All processing happens on your own machine. Photos and face data are never
uploaded anywhere by this app, and the repository ignores `people/`, `photos/`,
`output/`, `test_photos*/`, `models/` and `.env`.

- Only enroll people who have agreed to it, and delete their folder from
  `people/` (and their entry in `people/emails.json`) if they ask.
- Email addresses are stored only on your machine in `people/emails.json`, and
  only saved when you confirm the person agreed to receive their photos.
- Face recognition counts as biometric data processing, which is regulated in
  some places (for example Illinois' BIPA and the EU's GDPR). This is a
  personal portfolio project, not legal advice. Check the rules where you live
  and get consent before using it with other people's photos.
- No photos of real people are included in this repository, and none should be
  committed to it.

## Roadmap

- Pilot with a student organization (opt-in only) and collect feedback
- Read photos directly from an SD card
- Send a download link instead of attachments for large batches
- Measure group-photo accuracy with a labeled set
- Raspberry Pi version (a small box that sorts a card on its own)
- Suggest new reference photos when a person's matches are weak

## Acknowledgements

Face detection (YuNet) and recognition (SFace) models come from the
[OpenCV Zoo](https://github.com/opencv/opencv_zoo); see that repository for
their licenses.
- **Look-alikes can score above the default threshold.** In my test, one
  person's photo scored 0.38 against a different enrolled person, which would
  have been a wrong match at OpenCV's default of 0.363 but not at 0.40.
