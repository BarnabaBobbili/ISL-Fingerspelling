# Held digits, letter generalisation and live decoding

Run `python app/server.py` and open the local app. In Recognise, choose **Numbers, held still** for 0–9 or **Letters + geometry** for the experimental A–Z ensemble. The original single-letter model remains available. Flowing spelling uses the existing A–Z Conformer. Video uploads also offer CTC prefix beam search. In Sign, enter mixed text such as `A102` and use Pause or Resume to inspect a pose.

## Auto mode for mixed held signs

Select **Auto · held letters and numbers** in either camera or upload mode. Hold each sign briefly and release between repetitions. The original letter-only, number-only and flowing modes remain available. On camera, the buttons beneath the readout can replace the most recently typed sign with a plausible alternative. This covers 0/O, 1/I, 2/V, 8/V and 7/L, as well as competing predictions from the other vocabulary. After correcting, release the pose.

Auto uses the existing 36-class geometry checkpoint to estimate how much probability belongs to letters and digits. It redistributes the letter mass using the enhanced letter ensemble. If the smoothed best score is below 0.60, candidates of the same type as the preceding character receive twice the weight before normalisation. A space resets that preference. This heuristic can still make mistakes at type boundaries. The scores are uncalibrated. Auto is for held signs. The streaming Conformer vocabulary is unchanged.

| Auto, single frames without prior text | With second-hand recovery | Standard tracking, selected for Auto |
| --- | ---: | ---: |
| Selected real-video letters | 1,030 / 1,069 | 1,027 / 1,069 |
| ISL_DATA digits | 798 / 850 | 849 / 850 |
| Static_ISL digits | 524 / 671 | 559 / 671 |

Run `python -m src.evaluation.auto_report` with and without `--recover`. The letter rows use the respective cached landmarks. The digit rows include the server's padded detection retry. Standard tracking still missed 71 Static_ISL images, including 46 zeros. The browser sends landmarks and has no padded retry. Because the benchmarks informed the choice of tracker, treat these figures as exploratory. Synthetic 15 fps videos made from stills decoded A1B2V8I and 123456789 exactly after development. These checks exercise switching and hold timing. They do not establish mixed signing accuracy on a webcam.

## Blind frame review independent of model selection

Run `python -m src.evaluation.blind_frames` to sample 48 distinct held-out source videos using seed 2026. For each source the sampler chooses one segment uniformly, then one frame uniformly. It uses no recogniser, transcript, hand-presence test or alignment filter. The sample includes transitions. It estimates a different quantity from the selected-frame benchmark.

Open the generated local `review.html` in the batch directory. Each reviewer should label the images independently without seeing the manifest, scores or prior reviews. Use ? for uncertain or transitional frames and the dash for no sign. Export a separate file per reviewer. Keep images and individual reviews local.

```sh
python -m src.evaluation.blind_frames --score reviewer1.json reviewer2.json
```

The scorer verifies batch identity and image hashes. It scores only unanimous A–Z labels. It reports uncertain frames, disagreements and no-sign counts separately from the accuracy denominator, with disagreements included in the uncertain count. Missing detections on labelled letters count as errors. One file is sufficient for a pilot. The first visual pilot had 26 tentative labels and 22 uncertain frames. The original letter recogniser agreed on 18, the enhanced recogniser and Auto on 17 each. These are preliminary visual readings. Independent ISL-proficient human review is outstanding.

## 3D motion

The Sign page interpolates palm orientation separately from finger shape. Hands follow curved wrist paths, repeated signs dip together, and held poses retain their authored coordinates. The Side preset helps inspect overlap. Adjust speed while playing or paused. Disable Natural wrist motion before playback to use the previous interpolation. Run `node tests/avatar_motion.mjs` with Node 22.15 or newer to check transitions between all 36 signs and rest.

## What changed

The additional checkpoint `checkpoints/gesture.pt` contains two 36-class branches. The geometry branch combines normalised joint features and bone-angle cosines with learned attention from each fingertip to the opposite hand. Distance biases attention towards potential contacts. A presence mask disables cross-hand messages when only one hand is detected. Training includes random hand dropout, mirroring, rotations and depth changes.

The enhanced letter mode averages geometry probabilities with DH-GAT v2. For numbers, browser tracking sends landmarks alone. Uploads and the JPEG fallback also use a 32 × 32 RGB crop, with more weight on the CNN when geometry is uncertain. A missed hand gets a second detection attempt with edge padding on the server. Neither classifier fires without landmarks. Confidence in the new modes has not been calibrated.

The dedicated letter and digit modes each normalise over their own vocabulary. This matters because the original letter classifier assigned I to 460/460 detected ISL_DATA ones, V to 470/471 twos and V to 498/498 eights. It assigned O to 206/277 detected Static_ISL zeros. These are forced letter predictions, so the counts measure classifier collisions. They do not establish linguistic equivalence. Only Static_ISL provided zeros. The two datasets also contain different numeral variants. Avatar poses use a representative ISL_DATA sample for 1–9 and Static_ISL for 0. They need review by ISL users.

## Results from one training seed

| Evaluation | Original | Additional model |
| --- | ---: | ---: |
| A–Z held-out ISL_DATA, recovery enabled | 9,147 / 13,061 (70.03%) | 9,474 / 13,061 (72.54%) |
| A–Z selected video frames, recovery enabled | 1,025 / 1,069 (95.88%) | 1,032 / 1,069 (96.54%) |

| Digits | Geometry alone | Geometry + RGB and padded retry |
| --- | ---: | ---: |
| ISL_DATA 1–9 | 849 / 850 | 849 / 850 |
| Static_ISL 0–9 | 409 / 671 | 571 / 671 |

The letter holdout uses separate models trained without ISL_DATA. R accuracy dropped from 39.7% to 13.7% and Q remained at zero on that source. RGB alone as an addition to the geometry model reduced selected-frame letter accuracy from 995 to 986 correct, so the letter ensemble excludes it. The digit split reserves the final fifth per class per source by numeric filename. Near-duplicates may cross this split. With all ISL_DATA excluded during training, the geometry model recognised 2,790/4,231 digits there. On Static_ISL, the first detector missed 229 test images. The RGB branch increased correct predictions from 409 to 415 before padding. Padding recovered 158 of the misses, 156 correct. These are exploratory image results and do not establish performance on unseen signers.

## Audit of frame selection

The audit reads existing annotations and uses the existing split. Three test IDs and two validation IDs could not be matched. No annotations were edited. The full audit uses plain cached landmarks and the corresponding plain DH-GAT checkpoint. The known transcript still determines forced alignments, which can be unreliable for difficult clips.

| Test frame group | Frames | DH-GAT correct | Equal blend correct |
| --- | ---: | ---: | ---: |
| Original selection | 1,069 | 1,023 | 1,024 |
| Low posterior within accepted clips | 56 | 44 | 45 |
| Clips rejected by baseline CER threshold | 995 | 905 | 901 |

The pooled result with these plain landmarks is 1,972/2,120 for DH-GAT and 1,970/2,120 for the blend. The blend includes a branch trained on recovery-enabled data. Treat this comparison separately from the recovery-enabled benchmark.

For a blind spot check, run the frame audit without options. It samples 16 frames per group and saves shuffled review sheets under the ignored local `cache/frame_audit` directory. Review without opening the key. Pass one character per tile in numeric order to `--labels`, using ? for uncertain cases. The initial visual inspection left 31 of 48 uncertain. Only 13 of 17 tentative readings agreed with transcript labels. This small inspection still needs independent human verification. Keep the frames private.

## Live performance

The server batches pending landmarks at decode time. The browser caps outstanding packets at two, uses camera time, and checks the video clock when frame callbacks stall. The app requests 640 × 480 at 30 fps for flowing spelling and defaults to one PyTorch thread, configurable with `ISL_THREADS`.

On 104 matched validation clips, reducing the commit delay from 12 frames to 8 changed median peak-to-commit time from 400 to 267 ms and CER from 6.19% to 5.91%. The 8-frame run took 5.76 ms mean and 15.29 ms p95 per server step over 9,732 cached inputs. This excludes hand tracking, network and rendering. The original 12-frame default remains in the research evaluator for comparisons. Beam search is optional for offline use and has no claimed CER gain.

## Reproduction

Training requires local datasets, the existing recovery-enabled letter caches and original static split. The external comparison additionally requires the prior `dh_gat_v2_xsrc_r.pt` checkpoint. Full frame auditing requires both continuous landmark caches. Training replaces the new gesture checkpoint only.

```sh
python -m src.static.extract_digits
python -m src.static.train_gesture
python -m src.static.train_gesture --holdout
python -m src.evaluation.gesture_report
python -m src.avatar.build_digits
python -m src.evaluation.frame_audit --all-frames
python -m src.evaluation.frame_audit
python -m src.evaluation.live_replay --limit 104 --lag 12
python -m src.evaluation.live_replay --limit 104 --lag 8
python -m unittest discover -s tests -p test_gesture.py
```
