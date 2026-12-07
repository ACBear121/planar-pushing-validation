# Can contact simulation predict where a robot push ends?

**Shoupeng Wang · Independent study using MIT MCube data and MuJoCo 3.3.7**

The MIT experiment commands a pusher to travel 10 mm at 20 mm/s against a 90 mm steel square on plywood. Given the recorded pusher motion and the block’s initial pose, can MuJoCo predict whether the block finishes within tolerance?

**Fitting friction cut force error by 69%. All 1,200 placement decisions stayed the same.** The comparison changes only block–plywood friction, from MuJoCo’s default of 1.00 to 0.25, with pusher–block friction held at 0.25. Mean planar force RMSE fell from 5.53 N to 1.74 N on the final test set (D), which contained 12 new push conditions with 100 repeats each. The split and scoring rule were frozen before scoring.

[Read the seven-page research report (PDF)](docs/planar-pushing-report.pdf) · [Reproduce the study](#reproduce-the-study-and-generate-the-editable-excel-workbook) · [Inspect the test protocol](protocol/protocol.md)

## Which placements would the simulation accept?

A push passes when the block advances at least 6 mm, moves at most 2 mm sideways and rotates at most 3° in either direction. This study applies the same rule to the simulated and measured endpoints. The measured block passed in 303 of 1,200 trials.

![On the final 1,200 pushes, the native box passed all 303 measured successes and 497 failures. The selected 49-pad support passed 18 measured failures and rejected every measured success.](assets/placement-decisions.png)

| Model on final test D | Correct passes | False passes | Measured successes rejected | Correct rejections |
|---|---:|---:|---:|---:|
| Native box support | 303 | 497 | 0 | 400 |
| Selected 49-pad support | 0 | 18 | 303 | 879 |

Both models in this table use the same block–plywood friction (0.25) and pusher–block friction (0.22, estimated from measured sliding). The 49-pad model, with NoSlip off, had the lowest condition-weighted endpoint loss among four candidates on a separate selection set (C, 1,200 pushes). On D its mean absolute yaw error was 1.16°, compared with 1.32° for the box. Mean normalized endpoint loss fell from 0.637 to 0.554. The paired 95% resampling interval for the difference was −0.217 to +0.041.

For this block, surface, speed and placement rule, choosing the model by continuous pose error still left all 303 successful placements undetected. The table shows the cost of each kind of decision error separately.

## Reproduce the study and generate the editable Excel workbook

Use Linux x86-64, Python 3.12, a C compiler and FFmpeg with libx264. The previous full research rebuild used Python 3.12.16; numerical library versions are pinned. WSL2 provides a Linux environment on Windows. Set up the environment once:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

From the checkout, run:

```sh
python run_study.py --workdir ../pushing-run --jobs 4
```

Use a new writable output directory. The command retrieves the dataset through MIT’s published file link, checks its byte length and SHA-256, reconstructs the original pilot, executes the A/B/F calibration and E/C/D analyses, checks the outputs and writes **`../pushing-run/placement-validation.xlsx`**. Local outputs include figures, a browser-based explorer, the per-trial audit and a video. Logs are written to `../pushing-run/logs`. Allow several GB of working space. To run offline with a previously downloaded official ZIP, append `--archive /path/to/rect1_json.zip`. For an offline design check and command preview, use `python run_study.py --dry-run`.

With compatible local result tables already in hand, generate just the workbook:

```sh
python make_workbook.py --results ../pushing-run/results --out ../placement-validation.xlsx
```

Edit the advance, lateral and yaw tolerances on the first worksheet. Excel or LibreOffice recalculates both the measured and simulated pass/fail labels from the paired endpoints, as well as overall and per-condition counts. The study defaults are advance ≥6 mm, |lateral| ≤2 mm and |yaw| ≤3°. Changes in workbook tolerances explore alternative decision rules. They leave the frozen choice of model and all simulated trajectories intact.

## Reconstruct the experimental design

| Split | Conditions | Recorded pushes | Use |
|---|---:|---:|---|
| A | 1 | 100 | Infer support friction from centred pushes |
| B | 4 | 400 | Fit alternative pusher coefficients to endpoint poses |
| F | 8 | 799 | Estimate pusher friction from measured sliding |
| E | 8 | 776 | New repeats of familiar actions |
| C | 12 | 1,200 | Select support geometry and NoSlip setting |
| D | 12 | 1,200 | Confirm the selected and reference models |

The six splits contain 4,475 distinct records. Historical diagnostics involved an additional ledger of 51 records, including 15 reused in A or B. E excludes the 24 previously examined repeats. Each row of the allocation identifies the position, angle and repetition IDs. C, D and F are disjoint from preceding pilot actions. The published source archive contains identifiers, source checksums, a metadata-only filename list and aggregate findings. The download script retrieves the raw measurement files from MIT. Readers generate the per-trial result tables and prefilled workbook locally.

- [Study design](protocol/protocol.md), [C release note](protocol/C_release.md), [D release note](protocol/D_release.md). Historical wording in the copied protocol describes a **local Git freeze before scoring**. [Local commit IDs](docs/local-freezes.json) link the original records and Git parents; this public source export has a separate history and supplies no independent timestamp or authenticated prior registration.
- [Parameter provenance](docs/parameter-provenance.md). The friction estimate uses sliding contact where the block and pusher motions identify relative slip. The 799 F pushes contributed 783 accepted segments from 544 recordings. Endpoint fits selected 0.55–0.60, depending on the support model.
- [Analysis entry points](run_study.py). The primary scoring code is in `simrun.py`, `physics.py` and `native_step.c`. Per-trial QC, per-condition summaries and C/D model checks are generated under `results/`. A SHA-256 comparison of 18 primary tables and seven generated historical outputs is available with `python check_outputs.py --workdir ../pushing-run --strict`. Small floating-point changes across platforms can affect byte-level comparisons. The ordinary check separately verifies model selection and outcome counts.
- [Post-scoring sensitivity](review_friction.py). With pusher friction raised from the sliding estimate to 0.25, the native box keeps all 1,200 D decisions. For the selected 49-pad model, 11 earlier false passes become correct rejections and 10 earlier correct rejections become false passes. It passes 17 trials, all measured failures, and still rejects 303 successes. This reviewer check runs after the original model and test set were scored.

## Data and methods

MIT MCube’s [*Validation dataset for modeling*](https://mcube.mit.edu/push-dataset/) supplies the `rect1_json.zip` archive and the unreliable-file list. The data are retrieved from the original distribution; upstream attribution and terms apply.

- K.-T. Yu, M. Bauza, N. Fazeli and A. Rodriguez. [More than a Million Ways to Be Pushed: A High-Fidelity Experimental Dataset of Planar Pushing](https://arxiv.org/abs/1604.04038). IROS, 2016.
- M. Bauza and A. Rodriguez. [A probabilistic data-driven model for planar pushing](https://arxiv.org/abs/1704.03033). ICRA, 2017.
- [MuJoCo 3.3.7 documentation](https://mujoco.readthedocs.io/en/3.3.7/).
