# Captioning data preparation • revision 0.1

This CPU-only package prepares the data for controlled decoder-pruning experiments. It contains no model code, credentials, raw images or previously generated captions. No personal Drive mount is needed. Use Python 3.12 and a persistent data directory. On a new machine, point --root at the same mounted directory to reuse verified files.

## Start here

From the revision directory in the repository, run the following commands in a terminal. The audit retrieves COCO reference JSONs only. The pilot downloads 32 development images.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python prepare.py --root /workspace/caption_data --stage audit
python prepare.py --root /workspace/caption_data --stage pilot
```

Inspect split_ids.json and manifests/pilot.json before proceeding. A missing manifest indicates an incomplete stage. Rerun the same command to retry. Use one writer at a time. Keep prior outputs separate when changing the protocol. Files are cached per image, with full primary-frame decoding (JPEG or MPO) before reuse. A SHA-256 record supports later verification. The first successful download establishes the local hash, not an independent guarantee of provenance.

## Evaluation protocol

The legacy proxy IDs come from data/proxy_coco_200/proxy_coco_200_image_ids.txt at commit 7c3297dffb5ddaccc95bc51aaf8cc1db80982282 in omeryiilmazz/multi-objective-decoder-pruning-vlm-captioning. The legacy test ID list is derived from archived BLIP-2 LOW COCO predictions (blip2_coco_low_preds_2.json). The historical test set is checked via the SHA-256 digest of sorted numeric IDs, one per line. These IDs are audit inputs only. The legacy search used 200 of those 5,000 test images. Report that historical exposure even after rerunning the search.

Use the Salesforce LAVIS Karpathy ground-truth files listed in lavis/tasks/captioning.py. Sort the 5,000 validation IDs numerically and shuffle with Python random.Random(20261231). Save the resulting IDs. This data seed is independent of the optimizer seeds. All counts below are proposed protocol choices. They must be fixed before looking at final outcomes.

| Stage | Data | Permitted use |
| --- | --- | --- |
| pilot | 32 validation images | Debugging and timing only |
| search | 200 primary, 200 alternate, 500 ranking | Primary search, separate proxy sensitivity run, independent rank evaluation |
| confirm | 1,000 reserved validation images | Additional confirmation after freezing masks |
| final | 5,000 Karpathy test images | Final evaluation only |
| nocaps | 4,500 NoCaps validation images | External evaluation only |

Use the same command with the relevant --stage value. The unused 3,068 validation IDs remain outside the design. The ranking subset is for assessing prespecified candidates, never for tuning. Give each search method the same proxy within each comparison. Pass only the appropriate manifest to each experiment. The script checks COCO ID separation but cannot enforce how external training or evaluation programs use the data. Archive the frozen masks, configuration and code version before confirm, final or nocaps.

## Sources and recovery

- https://github.com/salesforce/LAVIS/blob/main/lavis/tasks/captioning.py
- https://cocodataset.org/#download
- https://nocaps.org/download

The official NoCaps reference link is hosted on Google Drive. The downloader attempts a public download without your account. If access is limited, obtain the official validation JSON from the link above and save it as sources/nocaps.json under the data root. A local validated file is accepted. Preserve the original reference captions and Open Images identifiers. NoCaps numeric IDs are local to that dataset. Never merge by numeric ID across datasets. The original normalized NoCaps file is not assumed identical to this release. If an individual image fails, check the official source or place the matching JPEG in images/<split>/ and rerun. Do not silently exclude missing examples. Follow source dataset terms.

The offline tests use historical proxy IDs and synthetic fixtures. Check source availability and integrity on each new host. If a schema or count check fails, inspect the data before changing the check. No GPU is required for this step.

## Preflight and full verification

From the revision directory, install requirements, then run `bash preflight.sh /workspace/caption_data` on a CPU host. This checks all three pinned annotation files, 32 pilot images, both 200-image proxies, 16 ranking images, 16 confirmation images and 32 examples each from COCO test and NoCaps. A diagnostic manifest never substitutes for a complete evaluation. The test samples are for file integrity checks only. Do not generate captions on them for tuning.

For a full readiness check, run the following after preflight. Use the same persistent mount. The download stage never runs model inference.

```bash
set -e
for stage in search confirm final nocaps; do
  python prepare.py --root /workspace/caption_data --stage "$stage" --workers 8
done
python verify.py --root /workspace/caption_data --full
```

Require a successful exit from the full checker before claiming complete coverage. It checks membership, image decoding, byte-level duplicates across groups, caption lists and file hashes. Investigate repeated bytes instead of silently removing records from official benchmarks. The data check does not demonstrate historical model execution or model performance. Never commit downloaded data, credentials or generated predictions to this directory.

## Design rationale

Use a 200-image search proxy to preserve the original per-candidate workload while moving selection off the test split. A second non-overlapping proxy of equal size probes subset sensitivity without changing evaluation cost. The pilot is separate so debugging cannot consume search or reporting examples. Ranking and confirmation samples serve different purposes. Use the former to measure proxy validity and the latter to assess frozen candidates on additional data. The legacy COCO benchmark remains historically exposed. Reserve NoCaps for cross-dataset evaluation.

A proposed initial design uses optimizer seeds 42, 43 and 44 on the same primary proxy. Retain 42 for continuity and show every run alongside descriptive variation. Three runs cannot establish precise population-level uncertainty. Repeat seed 42 on the alternate proxy for a paired diagnostic, then extend to the complete three-by-two design if feasible. A single paired contrast does not estimate the seed-by-proxy interaction. Fix budgets and selection rules before comparing final scores.

## Search core

Install requirements-search.txt in an isolated Python 3.12 environment. Run `python -m unittest -v`. The search core expects a caller-supplied deterministic scoring function. Its fixtures test logic only. They are not model results. Preflight has no pymoo dependency.

The binary representation avoids continuously valued offspring. Two-point crossover (pair probability 0.9) exchanges contiguous segments of the ordered decoder. Every offspring is eligible for independent 0.02 per-bit flips before feasibility repair. Uniformly restore enough removed blocks to satisfy the half-depth limit. Pymoo performs repair before duplicate filtering. The evaluator receives the retained mask as an immutable tuple. Each unique mask consumes one evaluation. The archive stores raw positive objectives, while pymoo minimizes their negatives. The attained set is computed from the complete archive even for a truncated last generation.

Random search samples uniformly from feasible bit strings by rejection. This is not uniform sampling over depths. Compare only supported depths and report missing coverage. For sensitivity ranking, minimize loss by sorting singleton masks by decreasing CIDEr, then break ties by block index. This deterministic control uses one evaluation per block and one additional evaluation per combined depth above one.

The representative masks are nearest ranks on distinct positive compression levels at 25%, 50%, and 75% of the attained range of ranks. This covers the interior without hand-selecting outliers. A tied rank uses the lower available rank. Equal objectives use lexicographic mask order. If fewer than three levels exist, report available levels without inventing labels.

Use a dedicated process and output folder per run. Pass the resolved generation settings, exact model revision, scoring recipe, complete proxy manifest hash and code revision in context. Restart with identical settings to replay cached proposals without re-running inference. Use a fresh folder to independently re-score archived masks. Do not treat a cache hit as replication. Wall time in each row measures the callback only. Account for total resource use separately.

## Source formats and operator diagnostics

Use prepare.read_image for inference. It explicitly decodes frame zero in RGB while leaving the raw file untouched. Some Open Images JPEGs use a multi-picture container. Check the primary image dimensions against the official NoCaps record. Never count secondary frames as separate inputs.

Run `python operator_check.py` to measure crossover and mutation separately before depth repair. This probe uses the pinned revision environment and synthetic complementary parents. It cannot recover the environment behind a historical score.
