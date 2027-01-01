# Face recognition in the vision service

Used by Gate turnstiles and kiosks (`/api/v1/vision/turnstile/match`), HR attendance selfies
and contractor face enrolment, through `VisionServiceBiometricVerifier` in mana-community-service.
The API and response fields are unchanged; the server still trusts only `verified`.

## What changed (Dec 2026)

| | Before | Now |
|---|---|---|
| Finding the face | Skin-colour blobs; a drawn oval with two dots counted as a face | YuNet face detector (OpenCV Zoo, MIT licence) |
| Identity | Hand-made 256-number gradient fingerprint; cannot tell people apart reliably | SFace, a 128-number embedding trained for face identity (OpenCV Zoo, Apache 2.0) |
| Gate matching (one face vs the whole society) | Best score over 0.78 wins | Best person must pass the threshold **and** beat the next person by a margin; otherwise nobody is matched |
| Enrolment photo | Any skin-coloured region | Exactly one face, at least 80 px, no mask |
| Caller thresholds | A caller could lower them | A caller can only make them stricter |
| Models missing or altered | n/a | 503; model files are SHA-256 checked before loading |
| No service key in production | Endpoints open to anyone who reaches port 8089 | Face endpoints answer 503 |

**Everyone must register their face again.** Old enrolments are the old 256-number
fingerprints; they cannot be compared with SFace and are refused with "Register the face again".

## Liveness (spoof resistance): still weak

Liveness is the same passive image check as before (sharpness, texture, skin tone, glare). It
rejects flat, blurred or washed-out pictures. It does **not** reliably reject a sharp printed
photo or a phone screen held up to the camera. Recognition is now real; presence is not proven.

Until a real liveness check is added, keep face matching as one factor with something else:
the geofence and kiosk-attestation checks the server already applies, a supervisor or guard
nearby, or a PIN for doors that matter.

## Options considered

| Option | Recognition | Liveness | Fits the current API | Data | Notes |
|---|---|---|---|---|---|
| **OpenCV Zoo YuNet + SFace (chosen)** | Good (SFace reports 99.4% on the LFW benchmark) | None built in | Yes: returns an embedding the server stores | Stays on our servers | Runs inside OpenCV, which the service already uses: no new package, CPU only. |
| InsightFace (ArcFace / buffalo models) | Better | None built in | Yes | Stays on our servers | The published model weights are for non-commercial research only; needs a commercial licence. |
| AWS Rekognition (Mumbai region) | Good | Yes: Face Liveness, a guided video check | No: faces live in Rekognition collections, not as embeddings in our database; the phone app needs the AWS liveness component | Faces sent to AWS; India region available | Pay per call. Strongest route to real liveness. |
| Azure Face | Good | Yes | No (same as AWS) | Faces sent to Microsoft | Identification needs Microsoft approval. |

SFace with this service keeps the server and apps unchanged and keeps face data in our own
systems. For the next step, add real liveness. Either use a passive anti-spoof model in this
service (check its licence for commercial use), or use a managed liveness check such as AWS
Face Liveness only at the moment of the punch, while matching stays here.

## DPDP (India data protection)

A face embedding is biometric personal data. Take explicit consent at enrolment, say what it
is used for (gate entry or attendance), let people withdraw and delete it, keep it no longer
than needed, and offer a non-face way to check in. Photos are not stored by this service; the
server stores the embedding and its hash.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `VISION_SERVICE_KEY` | (empty) | Shared key; the server sends it as `X-Vision-Service-Key` (`MANA_VISION_SERVICE_KEY`). Required in production. |
| `FACE_MODEL_DIR` | `models` | Where `scripts/fetch_models.py` puts the models (the Docker image has them in `/app/models`). |
| `FACE_MATCH_THRESHOLD` | `0.42` | SFace cosine similarity needed to match. The model authors' same-person cut-off is 0.363. |
| `FACE_MATCH_MARGIN` | `0.06` | How far the best person must be ahead of the next one. |
| `FACE_MIN_SIZE_PX` | `80` | Smallest face accepted, in pixels. |
| `FACE_DETECT_SCORE_THRESHOLD` | `0.85` | YuNet detection confidence. |
| `MIN_LIVENESS_SCORE` | `0.60` | Passive liveness score needed (see above). |

**Calibrate before go-live.** Put two or more photos each of at least 10 consenting people,
taken on the real kiosk cameras, in a folder (one sub-folder per person). Then run
`FACE_TEST_PHOTOS=<folder> python -m pytest tests/test_face_models_real.py -s`.
It prints the lowest same-person score and the highest different-person score; set the
threshold between them, nearer the different-person side for doors.

## Installing the models

    python scripts/fetch_models.py          # into ./models, checked against pinned SHA-256

The Docker build runs this and fails if a checksum does not match. The sources are
`opencv/opencv_zoo` at commit `48b10fa5` (YuNet 2023mar, 233 KB; SFace 2021dec, 39 MB).
