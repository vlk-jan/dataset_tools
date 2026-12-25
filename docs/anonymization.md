# Anonymizing a release

A public root carries the camera images with every face, licence plate and the
head of every detected person filled with a flat colour. `helhest-anonymize`
builds that root from a private one, records what it did to every frame, and
checks the result. The private build roots (`HELHEST_v2_3` ... `v2_5` and older)
keep the originals and are never published.

## What it does

| Step | How |
| --- | --- |
| Faces, licence plates | [EgoBlur Gen2](https://github.com/facebookresearch/EgoBlur) (Meta; Apache-2.0 code and weights), one model each |
| People | [RT-DETR](https://huggingface.co/PekingU/rtdetr_r101vd_coco_o365) R101, COCO + Objects365 (Apache-2.0), pinned revision; the top 25 % of each person box, its central 80 %, is filled as a fallback head box when no tight face box already falls inside it (the body is kept). The robot's own tyres, seen at the image edges by the middle-row 3x3 tiles, come out as people at fixed places (`Select.tyres`); such a box is dropped unless another person or face candidate (score ≥ 0.3) has its head inside its head box. "Top" is the box's end that is up in the world: where the scene's `gravity_align.npy` says the robot lies on its side or roof, the head box is taken from the matching end. A person box whose top is a tile's edge, overlapping a taller box of the same person, is a tile's view of the lower body and gives no head. Catches people seen from behind or too small for a face detector |
| Views | every detector runs on the full frame and on 2x2 and 3x3 overlapping tiles (about 1.4x and 2x the full frame's scale after EgoBlur's 1200 px resize), so small faces are seen enlarged |
| Selection | per-detector score thresholds (face boxes ≥ 180 px dropped: on a low fisheye rig, boxes that large are asphalt/sky/tyre hallucinations); gaps of up to 7 frames (0.5 s) in a track are bridged, and track ends are extended by 2 frames (1.2x the box); a box links only to one within 2x its size |
| Fill | face boxes dilated 1.25x, head and plate boxes 1.05x, snapped outward to the 16 px JPEG block grid, and every connected region set to its mean colour: irreversible, and it decodes exactly flat, which the checks rely on |
| Encoding | a frame without boxes keeps the camera's bytes; a frame with boxes is re-encoded once at JPEG q95 4:2:0 (the camera's settings; about 0.2 grey levels mean change outside the boxes) |
| Logos | not filled: a logo is not personal data. The human audit looks for legible personal text (names, phone numbers) too; finds become manual boxes |

The per-scene record, `<scene>/anonymization.json` and `<scene>/anonymization.npz`,
ships with the root:

| Key (`.npz`) | Shape | Content |
| --- | --- | --- |
| `src_sha256`, `out_sha256` | (F,) `S64` | SHA-256 of each source image and of the image in this root |
| `top_score` | (F, 3) `float32` | per frame, the highest raw score of the face, plate and person detectors in any view; NaN would mean a frame no detector saw |
| `candidates` | (C, 7) `float32` | every raw detection with score >= 0.1, from every view (about 7 kB per frame compressed): `frame, detector (0 face, 1 plate, 2 person), score, x0, y0, x1, y1` |
| `boxes` | (B, 8) `float32` | the filled boxes: `frame, class (0 face, 1 plate, 2 head, 3 manual), origin (0 detected, 1 bridged or extended), score, x0, y0, x1, y1` |

`anonymization.json` holds the models (file SHA-256, model revision), the
detection and selection settings, the manual boxes' digest and counts. A
consumer that wants to keep filled pixels out of a loss builds the mask from
`boxes`.

Because the record keeps every candidate, changing a threshold or adding a
manual box rewrites the images in minutes, with no detection: run the same
`helhest-anonymize run` again with the new `--set` / `--manual`.

## Setup

**Environment.** A third virtual environment, apart from `.venv` (EgoBlur pins
torch 2.9.1 and Python < 3.13; on the cluster use the container's interpreter,
as for `.venv`):

```bash
uv venv --python 3.12 .venv-anon
uv pip install --python .venv-anon -e ".[anon,test]"
```

**EgoBlur weights.** Request them at
[projectaria.com/tools/egoblur](https://www.projectaria.com/tools/egoblur)
(an email form), unzip `ego_blur_face_gen2.jit` and `ego_blur_lp_gen2.jit` into
one directory, e.g. `/mnt/personal/$USER/projects/dataset_tools/anonymization/models/egoblur`. They are Apache-2.0 but not
redistributed with the dataset.

**RT-DETR and the checker models.** Compute nodes may have no internet; fetch
the weights once on the login node:

```bash
export HF_HOME=/mnt/personal/$USER/projects/dataset_tools/anonymization/models/hf_cache
.venv-anon/bin/python -c "
from dataset_tools import anonymize as an
an.Persons(an.PERSON_MODEL, an.PERSON_REVISION, 'cpu'); an.Residual()"
```

## 1. Tune on labelled frames

The defaults (face 0.5, plate 0.5, person 0.6; head box top 25 %, central 80 %
as fallback when no face box sits inside it; dilation 1.25x on faces, 1.05x on
heads/plates; face boxes ≥ 180 px dropped) were tuned on 1,000 hand-labelled
Stromovka frames (`helhest-anonymize eval`): 99.1 % recall on identifiable faces
(214/216 at ≥ 90 % cover, 95 % lower bound 97.1 %), 100 % on identifiable plates
(6/6, lower bound 60.7 %), and 1.04 % mean image area filled. Re-tune on labelled
frames for a new rig or camera. A threshold cannot go
below 0.1, the score down to which the record keeps detections.

1. Draw frames to label from the **private** root, weighted towards where
   people are (Stromovka), and keep the copy private, it holds the originals:

    ```bash
    helhest-anonymize sample /mnt/personal/$USER/HELHEST_v2_5 /mnt/personal/$USER/projects/dataset_tools/anonymization/labels \
        --n 1000 --scenes 0000,0001,0002,0029,0030,0031,0032,0033,0034,0035
    ```

2. Label every face and licence plate in `frames/` (e.g. in CVAT), with a
   boolean attribute `identifiable` (a face you could recognise, a plate you
   could read), and export COCO JSON. The file names (`NNNN_FFFFF.jpg`) carry
   scene and frame.
3. Anonymize those scenes (step 2 below) and measure recall at other settings
   without detecting again:

    ```bash
    helhest-anonymize eval /mnt/personal/$USER/HELHEST_v2_6 labels.json
    helhest-anonymize eval /mnt/personal/$USER/HELHEST_v2_6 labels.json --set face=0.15 --set person=0.2
    ```

   `eval` reports recall per class, for identifiable instances, by width and by
   distance from the image centre (the fisheye's periphery is where detectors
   are weakest), each with its 95 % lower bound, plus the mean fraction of the
   image filled. Aim for identifiable recall of at least 0.99 and look at what
   it misses. If the periphery or small faces fall short, the next steps are
   more tiles or a detector fine-tuned on these labels.

## 2. Anonymize

```bash
mkdir -p slurm/slurm_out
WEIGHTS=/mnt/personal/$USER/projects/dataset_tools/anonymization/models/egoblur ANON_ARGS="--set face=... --set plate=... --set person=..." \
    sbatch --array=0-35 slurm/anonymize.batch /mnt/personal/$USER/HELHEST_v2_5 /mnt/personal/$USER/HELHEST_v2_6
```

Each task writes `<dst>/<scene>/` as a real directory: `images/` as real files,
the record, and every other entry of the source scene as a relative symlink to
where it really lives (clouds, height maps, labels, ...). It refuses to write
through a symlinked scene or `images/`. It then checks the scene against its
source (every frame). Without Slurm: `helhest-anonymize run <src> <dst> --weights DIR [--scenes ...]`.

## 3. Check

```bash
WEIGHTS=/mnt/personal/$USER/projects/dataset_tools/anonymization/models/egoblur \
    sbatch --array=0-35 slurm/anon_check.batch /mnt/personal/$USER/HELHEST_v2_6 /mnt/personal/$USER/HELHEST_v2_5 /mnt/personal/$USER/projects/dataset_tools/anonymization/check
```

| Code | Severity | Meaning |
| --- | --- | --- |
| `ANON_MISSING` | ERROR | the scene has no (readable) record |
| `ANON_LINK` | ERROR | `images/` does not live beside the record, or an image is a symlink (e.g. linked to the originals) |
| `ANON_FRAMES` | ERROR | the record does not cover exactly the scene's images |
| `ANON_UNPROCESSED` | ERROR | a frame some detector never ran on |
| `ANON_HASH` | ERROR | an image differs from the record, or a frame with boxes is unchanged (or the reverse) |
| `ANON_FILL` | ERROR | a filled box is not flat in the image |
| `ANON_SOURCE` | ERROR | (`--source`) the original no longer hashes as recorded, or a filled frame changed outside its boxes |
| `ANON_RERUN` | ERROR | (`--rerun N`) re-detecting N random source frames does not give the recorded scores, or other models |
| `ANON_RESIDUAL` | WARN | (`--residual N`) an independent face (CenterFace) or plate (YOLOv9) detector fires outside the fills on the anonymized image |
| `ROOT_ANON` | ERROR / WARN | some scenes have no record, the manifest does not declare the anonymization, or scenes used different settings (WARN) |

`check --scenes` checks only those scenes and skips the root checks (the Slurm
array uses it while other scenes are still being written); run `check` once on
the whole root before publishing. `helhest-validate` runs the cheap part (record, links, frame coverage, hashes
and fills of a random sample) on every scene that has a record, and the root
checks; `validation_expect.json` cannot downgrade any `ANON_*` code.

Review `anon_check/<scene>/residual.csv` with the outlined frames in
`anon_check/<scene>/residual/`: mark each row `fp` (not a face or plate) or
`miss`. Copy the misses into a manual-box CSV (`scene,frame,x0,y0,x1,y1`, corners in
pixels; a row that is not on a frame or not a box inside the image is refused) and
rewrite the scenes with `ANON_ARGS="... --manual that.csv"`; pass the reviewed
file as `REVIEWED=` to the next check so the false positives stay quiet. The
independent detectors share their training data (WIDER FACE) with nothing in
the pipeline, but they are a filter, not a proof: a clean report says nothing
about what they also miss.

## 4. Human audit

The only measurement of what everything missed. Draw frames from the
**anonymized** root, leaving out the labelled ones, look at each at full
resolution, and write `ok` or `leak` (an identifiable face, a readable plate,
legible personal text) into `audit.csv`:

```bash
helhest-anonymize sample /mnt/personal/$USER/HELHEST_v2_6 /mnt/personal/$USER/projects/dataset_tools/anonymization/audits/v1 --n 3000 --exclude labels.json
helhest-anonymize bound /mnt/personal/$USER/projects/dataset_tools/anonymization/audits/v1/audit.csv
```

`bound` gives the one-sided 95 % Clopper-Pearson upper bound on the share of
frames that leak: with no leak, 299 frames bound it at 1 %, 998 at 0.3 % and
2995 at 0.1 %. A second sample restricted to the scenes with people
(`--scenes`) bounds the rate where it matters. Fix every leak found (manual
boxes, or a threshold) and draw a fresh sample after a change: a bound holds
only for the images it was measured on. Put the result into the spec's
`anonymization.audit` (see `docs/releases/v2_6.json`).

## 5. Finalise and publish

```bash
slurm/finalize_v2.sh /mnt/personal/$USER/HELHEST_v2_6 docs/v2_4_bags.csv docs/releases/v2_6.json
```

The spec's `anonymization` block reaches `manifest.json` and the README.
`make_atlas.py` redraws every thumbnail from the anonymized images (a thumbnail
older than its image is never kept). Root-level files of the private root that
hold no pixels can be copied (`heightmap_parity.npz`, `scalr_keyframes.lst`);
never copy `atlas/thumbs/` or a viewer cache.

To publish, copy with links followed, then confirm the copy is the root byte
for byte (no output means identical):

```bash
rsync -aL --delete /mnt/personal/$USER/HELHEST_v2_6/ subtdata:/data/HELHEST_v2_6/
rsync -aLn --checksum --delete --itemize-changes /mnt/personal/$USER/HELHEST_v2_6/ subtdata:/data/HELHEST_v2_6/
```

Publish at a new URL and remove the old directory: the viewer mirrors a URL
root's frames into each user's cache and treats a published root as never
rewritten in place, so an old URL keeps serving cached originals. Anyone who
opened the old root by URL should run the viewer once with `--clear-cache`.
