# Building a release root

A release root is built entirely using tools in this repository, in two stages.
The first stage operates per bag: extracting the data, rotating odometry into
the cloud coordinate frame, generating height maps, and validating each scene.
The second stage operates on the whole root: producing the manifest, dataset
splits, keyframe lists, README, full validation report, and atlas.

The steps below use the Slurm jobs in `slurm/` on the CTU RCI cluster. The same
steps [without Slurm](#without-slurm) follow at the end.

## 1. Describe the release

A release is described by two tracked files in `docs/`. These files live in
the repository, not on this site:

**The bag list**,
[`docs/v2_<n>_bags.csv`](https://github.com/vlk-jan/dataset_tools/tree/main/docs)
(e.g.
[`docs/v2_4_bags.csv`](https://github.com/vlk-jan/dataset_tools/blob/main/docs/v2_4_bags.csv)):
one row per scene, in scene order, with the header

```
scene,session,bag_dir_on_subtdata,bag_size_gb,bag_start_utc,duration_s,lidar_msgs,camera_msgs[,extract_args]
```

The jobs parse columns by position, so `scene` must be the first column and the
bag directory the third. The optional `extract_args` column holds extractor
options for that bag alone, such as `--trim_idle 60 10`. Bag lists are
cumulative: each release lists every scene in its root, including those from
earlier releases. The jobs split rows on raw commas (not quoted CSV), so no
field, `extract_args` included, may contain a comma.

**The spec**,
[`docs/releases/v2_<n>.json`](https://github.com/vlk-jan/dataset_tools/tree/main/docs/releases):

- Required: `dataset_version`, `bags` (the list above, relative to the
  repository root) and `held_out.scenes`.
- Optional: `inherit` (a spec to merge under this one; [`helhest_v2.json`](https://github.com/vlk-jan/dataset_tools/blob/main/docs/releases/helhest_v2.json)
  holds text shared across releases for this rig), `title`, `summary`,
  `held_out.decision` and extra `held_out` keys (e.g. `held_out.support`),
  `bag_host`, `images`, `corrections`, `sessions`, `excluded`, `terrain_notes`,
  `defects`, `open_items` and `curation` (becomes `atlas/curation.json`).

Use
[`docs/releases/v2_4.json`](https://github.com/vlk-jan/dataset_tools/blob/main/docs/releases/v2_4.json)
as a template. The spec's descriptive blocks (`rig`, `camera`, `gps`,
`odometry`, `sessions`, ...) and `bag_host`, `images`, `corrections` and
`held_out` are copied or merged into the manifest; everything else is measured
from the scenes.

## 2. Extract every bag

From the repository root on a login node, with `.venv` built inside the
container (see [Installation](installation.md#container-ctu-cluster)), and
key-based ssh from the cluster to subtdata: each task rsyncs its bag from
`$SUBTDATA` (default `$USER@subtdata.felk.cvut.cz`). `EXTRACT_ARGS` adds
extractor options to every task of a submission, after the row's own
`extract_args`.

```bash
mkdir -p slurm/slurm_out
CSV=docs/v2_4_bags.csv HM_ARGS="--set statistic=p90 --set tie_jitter=none" \
    sbatch --array=0-35%4 slurm/extract_v2.batch /mnt/personal/$USER/HELHEST_v2_4
```

The array range covers the rows of the bag list (`0` to rows - 1); `%4` caps
how many jobs run at once. `CSV=` and the root are required. `HM_ARGS` sets
the height-map settings; the tool's defaults are not v2.4's, so a v2.4 build
passes the p90 settings shown. A root that links in an
earlier release's scenes is submitted with the range of its new rows only.

Each array task produces one finished scene:

1. copies its bag with `rsync` from `subtdata` to node-local scratch;
2. runs `helhest-extract` on it, with the row's `extract_args`;
3. runs `helhest-odom-frame measure`, then `apply` if the measurement succeeded.
   A scene with too little travel to measure (`measure` exits 3) keeps the
   Odin1's own odometry and gravity alignment, with a warning; any other
   failure of `measure` (a crash, open3d not loading) stops the task;
4. runs `helhest-heightmap` with `HM_ARGS`;
5. validates the scene, moves it into `<root>/<scene>/`, and writes the report
   to `<root>/.validation/<scene>.csv`. A scene already there is replaced
   whole, except for DRIFT's `proprio_labels/` and `driven_similarity/`,
   which are always kept in the new scene as `<name>.stale-YYYYmmdd-HHMMSS`
   only, even when `data_ts.txt` is unchanged: the task has just rebuilt the
   odometry rotation, `gravity_align.npy` and the height maps they were
   computed from. Earlier `*.stale-*` copies of them come along. A symlink
   (the whole old scene, or one of those directories) is not carried: only
   the link is removed, and the release it points into keeps its files.

A task skips a scene whose `source_bag.txt` already names the same bag, so
resubmitting the same range resumes. The job checks only that file, not the
frame counts. A scene that holds a *different* bag stops the task. `FORCE=1`
re-extracts the scene in both cases. A scene that fails validation is not
published unless
`FORCE_PUBLISH=1` is set. The exit code names the failing step:

| Exit code | Step |
| --- | --- |
| 10 | fetching the bag |
| 11 | extraction |
| 12 | publishing the scene, or `<root>/.<scene>.old` left by an interrupted publish (recover DRIFT's directories from it by hand, remove it, resubmit) |
| 13 | the scene holds a different bag |
| 14 | validation |
| 15 | the odometry-frame rotation (`measure` failing other than with too little travel, or `apply`) |
| 16 | the height maps |

Logs go to `slurm/slurm_out/`. `SIF` and `REPO` override the container image
and the checkout; `slurm/README.md` lists every site-specific value.

## Anonymize (a published root)

A root that will be published goes through [Anonymization](anonymization.md)
first: `slurm/anonymize.batch` writes an anonymized copy of an extracted root
(images replaced, everything else linked), `slurm/anon_check.batch` checks it,
and the copy is then finalised below with a spec that carries an
`anonymization` block (e.g. `docs/releases/v2_6.json`).

## 3. Finalise the root

On the login node, not through `sbatch`:

```bash
slurm/finalize_v2.sh /mnt/personal/$USER/HELHEST_v2_4 docs/v2_4_bags.csv docs/releases/v2_4.json
```

This runs `helhest-release` (root-level files), validates the whole root into
`<root>/validation.csv`, and draws the viewer's atlas with
`scripts/make_atlas.py`. It exits 2 if `helhest-release` fails; otherwise with
the validation step's exit code. Atlas problems are logged but do not change
the exit code. The spec (third argument) is optional: without it the script
only rewrites `scenes.csv` and declares the image format, with no manifest or
keyframe lists.

## 4. Check it

```bash
helhest-validate <root> -v           # include INFO findings
helhest-disk-usage <root> --all     # rescan every scene for the viewer
helhest-viewer <root> --open         # look at it
```

## Without Slurm

Extract one bag per bag-list row, each with `--start_index` set to its scene
number and that row's `extract_args` (bags fetched into one local directory
`<bags>`, keeping their directory names):

```bash
tail -n +2 docs/v2_4_bags.csv | while IFS=, read -r scene _ bag _ _ _ _ _ args; do
    helhest-extract "<bags>/$(basename "$bag")" <root> --start_index "$((10#$scene))" $args
done
helhest-odom-frame measure <root> --fits fits.json
helhest-odom-frame apply   <root> --fits fits.json
helhest-heightmap <root> --set statistic=p90 --set tie_jitter=none
helhest-release   <root> --spec docs/releases/v2_4.json
helhest-validate  <root> --csv <root>/validation.csv
.venv/bin/python scripts/make_atlas.py <root> --bags docs/v2_4_bags.csv
```

`measure` skips a scene with too little travel (printing it) and then exits 3;
`apply` skips every scene missing from `fits.json`, which keeps its own odometry.
Run `helhest-odom-frame` before `helhest-heightmap`, because `apply` rotates
`gravity_align.npy`, which the height maps are levelled with; if odom-frame is
re-run on a scene that already has maps, rebuild them with `--overwrite`.

## Rebuilding only the height maps

After a root's clouds or `gravity_align.npy` change:

```bash
VERIFY=0 sbatch --array=0-35 slurm/heightmaps.batch <root>                 # array index = scene
RESETTINGS=1 VERIFY=0 HM_ARGS="--set statistic=p90 --set tie_jitter=none" \
    sbatch --array=0-35 slurm/heightmaps.batch /mnt/personal/$USER/HELHEST_v2_4   # v2.4 root
helhest-heightmap <root> --scenes 0003 --overwrite                         # or by hand
```

By default (`VERIFY=1`) the batch job first rebuilds a sample of the existing
maps from the scene's current inputs and refuses to write unless they match.
That check is for rebuilding with unchanged clouds and `gravity_align.npy`
(new code, or the same settings again); after the inputs changed the old maps
cannot match, so pass `VERIFY=0` as above. The job passes `HM_ARGS` through
to `helhest-heightmap` and refuses settings other than those in the scene's
`height_maps.json`, like the tool without `--overwrite`; `RESETTINGS=1`
rebuilds at the new settings. The v2.3 and v2.4 roots have no per-scene
`height_maps.json` (their settings are only in the root's `manifest.json`), so
a scene with `height_maps/` and no `height_maps.json` is refused unless
`RESETTINGS=1`, with `HM_ARGS` set to the settings it should have: v2.4's maps
use `statistic=p90` and no tie jitter, not the tool's defaults (by hand, pass
the same `--set` options). Such a scene is checked at those settings, so moving
it to other settings (e.g. v2.4 to v2.5's) also needs `VERIFY=0`.
`--scenes` takes comma-separated scene directory names, e.g. `0003,0004`. The
job refuses a scene that is a symlink or whose height map files are; the tool
will not write through height maps linked from another root, so build them in
the root that owns them.
