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

1. **Find the faces**: the SCRFD-500M detector, which also locates the eyes, nose and mouth. Faces it is unsure of are checked in all four rotations, so sideways and upside-down photos work.
2. **Line them up**: rotate and scale each face to a standard position.
3. **Shortlist, in group photos**: a small, fast model (MobileFaceNet) picks the five most promising pairs.
4. **Describe the face**: an ArcFace ResNet-50 trained on WebFace600K turns the face, and its mirror image, into 512 numbers.
5. **Compare**: the cosine similarity of the two descriptions is the score, shown out of 100. It is not a percentage chance.
6. **Know when not to answer**: some faces are too blurred, dark or overexposed for the recogniser to read, and such faces all look alike to it ([Deng et al., 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf)). The app recognises them and says "Can't tell". If both photos are merely poor, they must score 10 points higher to count as a match.

With the camera, the face is followed about 13 times a second and up to eight views of it are combined, skipping blurry, dark or turned-away ones. After that it is recognised again once a second, to save power. A liveness model also checks that the camera sees a person rather than a printed photo or a screen.

Everything runs on the processor, using up to four cores. The page needs about 1 to 1.3 GB of memory with four workers, and less on computers with little memory or few cores. At start-up a known input is run through the models, and the app refuses to start if the answers are wrong. If part of the engine crashes or hangs, it is restarted and the work repeated, which can take half a minute.

## Accuracy

Measured with this app's own code and model files on [LFW](http://vis-www.cs.umass.edu/lfw/), the standard benchmark of news photos:

- **99.80%** correct on the official 6,000-pair test (the model's authors report 99.83%). A face was found in all 7,701 photos.
- With one photo of each pair ruined on purpose (a quarter of the resolution, plus noise), 0.6% of same-person pairs were missed when 1 in 10,000 different-person pairs was let through.
- In a simulated crowd of 100, the shortlist included the right face 99.8% of the time.
- The settings, using every possible pair of those photos (29.6 million of different people, 8,101 of the same person):

| Strictness | Match from | Different people wrongly matched | Same person not matched |
| --- | --- | --- | --- |
| Lenient | 25 | about 1 in 7,000 pairs | 0.2% |
| Balanced (default) | 32 | about 1 in 110,000 pairs | 0.4% |
| Strict | 42 | about 1 in 740,000 pairs | 1.2% |

These are the odds for one comparison. Searching a photo of 20 people gives chance 20 tries, so false matches become about 20 times likelier; the "1 in N" line in the app allows for this. Use Strict for large groups.

Scores up to 10 points below the match line (20 if a photo is poor) are shown as "Unclear" instead of "Different people".

### Ruined photos

`tools/stress.js` ruins both photos of a pair in 21 ways and records the verdict. For 60 people who were not used to set the rules (Balanced; "unsure" means "Unclear" or "Can't tell"):

| Both photos | Same person: matched | unsure | called different |
| --- | --- | --- | --- |
| Untouched, sideways, upside down, dark, low contrast or tinted blue | 98% | 0% | 2% |
| Sunglasses | 97% | 2% | 2% |
| Face mask | 90% | 8% | 2% |
| Strong noise | 85% | 13% | 2% |
| Overexposed | 76% | 25% | 0% |
| 1/6 size | 83% | 15% | 2% |
| 1/10 size | 27% | 68% | 5% |
| Heavily blurred | 52% | 48% | 0% |

The 2% is one pair, which also fails untouched. Across all 21 ways, 2 of about 142,000 pairs of ruined photos of different people were called the same person. Strong noise, overexposure and glare can also hide a face completely (6%, 6% and 30% of photos).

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
| `tools/` | Development only: rebuilds `assets/` and reruns the accuracy and stress tests |

To rebuild the assets, download `buffalo_l.zip`, `cheetah_s.zip` and `liveness.onnx` from InsightFace's GitHub releases and run `tools/shrink-models.py`, `tools/pack-assets.js` and `tools/make-calibration.js`. To repeat the accuracy tests, use `tools/lfw-embed.js`, `tools/lfw-score.js` and `tools/stress.js`. Each file explains its arguments.
