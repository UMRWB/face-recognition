# Face Match

Checks whether two faces are the same person: two photos, or a photo and the live camera. It is plain HTML, CSS and JavaScript, and runs entirely on your device with no server, installation or internet connection.

## Use it

1. Download the whole folder, including `assets/` (about 46 MB, mostly the recognition models).
2. Double-click `index.html`. Use a current version of Chrome or Edge.
3. Wait a few seconds for "Ready", then add your photos or start the camera.

If a photo has several faces, the app compares them all and uses the most similar one; click a face to choose it yourself. If both photos have several, it finds the closest pair. A crowd of 60 takes about three seconds. The browser asks for permission each time you use the camera.

## Privacy

- The page's security policy (`Content-Security-Policy` in `index.html`) tells the browser to block every network connection, so photos cannot leave the device even if there were a bug in the code.
- Nothing is written to disk. Closing the page discards everything.

## How it decides

1. **Find the faces**: the SCRFD-500M detector, which also locates the eyes, nose and mouth.
2. **Line them up**: rotate and scale each face to a standard position.
3. **Shortlist, in group photos**: a small, fast model (MobileFaceNet) picks the five most promising pairs.
4. **Describe the face**: an ArcFace ResNet-50 trained on WebFace600K turns the face, and its mirror image, into 512 numbers.
5. **Compare**: the cosine similarity of the two descriptions is the score, shown out of 100. It is not a percentage chance.

With the camera, the face is followed about 13 times a second and up to eight views of it are combined, skipping blurry, dark or turned-away ones. After that it is recognised again once a second, to save power. A liveness model also checks that the camera sees a person rather than a printed photo or a screen.

Everything runs on the processor, using up to four cores. At start-up a known input is run through the models, and the app refuses to start if the answers are wrong.

## Accuracy

Measured with this app's own code and model files on [LFW](http://vis-www.cs.umass.edu/lfw/), the standard benchmark of news photos:

- **99.82%** correct on the official 6,000-pair test (the model's authors report 99.83%). A face was found in all 7,701 photos.
- With one photo of each pair ruined on purpose (a quarter of the resolution, plus noise), 0.6% of same-person pairs were missed when 1 in 10,000 different-person pairs was let through.
- In a simulated crowd of 100, the shortlist included the right face 99.8% of the time.
- The settings, using every possible pair of those photos (29.6 million of different people, 8,101 of the same person):

| Strictness | Match from | Different people wrongly matched | Same person not matched |
| --- | --- | --- | --- |
| Lenient | 25 | about 1 in 7,000 pairs | 0.2% |
| Balanced (default) | 32 | about 1 in 110,000 pairs | 0.4% |
| Strict | 42 | about 1 in 740,000 pairs | 1.1% |

These are the odds for one comparison. Searching a photo of 20 people gives chance 20 tries, so false matches become about 20 times likelier; the "1 in N" line in the app allows for this. Use Strict for large groups.

Scores up to 10 points below the match line are shown as "Unclear" instead of "Different people".

Expect worse results with blurry, very small, side-on or decades-old photos. False matches are also more likely between people of the same sex, age group and ethnicity than between the random pairs counted here. Some of the counted errors are mistakes in LFW itself, such as one person listed under two names.

## Limits

- **A match is evidence, not proof.** Identical twins, close relatives and lookalikes can match. Have a person review any result that affects someone.
- **Accuracy varies between groups of people.** The model's authors report lower accuracy on East Asian faces (75% of true matches found at a very strict setting) than on Caucasian (95%), South Asian (93%) or African (90%) faces.
- **The liveness check deters casual cheating only.** It can be fooled, for example by a video fed in through a virtual camera, and it can wrongly reject real people in poor light. Do not use it on its own to protect anything valuable.
- **Face data is legally sensitive** in many places (GDPR, Illinois BIPA and others). Get consent.

## Licences

- **The models are for non-commercial research use only.** They come from [InsightFace](https://github.com/deepinsight/insightface); for commercial use, contact them for a licence at recognition-oss-pack@insightface.ai, or swap in models you have the rights to.
- ONNX Runtime Web is under the MIT licence, © Microsoft.

## For developers

| Path | What it does |
| --- | --- |
| `js/core.js` | Alignment, detector decoding and scoring; pure functions |
| `js/engine.js` | Runs the models in Web Workers and shares out the work |
| `js/decision.js` | Thresholds, verdicts and photo-quality rules |
| `js/app.js` | The page |
| `assets/` | Models and runtime, packed as scripts because `file://` pages cannot `fetch` |
| `tools/` | Development only: rebuilds `assets/` and reruns the accuracy test |

To rebuild the assets, download `buffalo_l.zip`, `cheetah_s.zip` and `liveness.onnx` from InsightFace's GitHub releases and run `tools/shrink-models.py`, `tools/pack-assets.js` and `tools/make-selftest.js`. Each file explains its arguments.
