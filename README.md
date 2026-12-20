# FreeBridge · independent PyTorch reproduction

Implementation of [Wang et al., *FreeBridge: Variational Schrödinger Bridges for Cellular Transition Dynamics*](https://arxiv.org/abs/2606.11286v1), developed from the paper without consulting the authors' implementation.

Given separate control and perturbed cell populations, learn a time- and condition-dependent drift in a fixed feature space. At inference, supply control embeddings and a known condition to draw stochastic **latent** trajectories. These are simulated paths. Fixed cells provide no observed single-cell time series.

**Validation scope.** See [the BBBC021 integration run](validation/README.md) for data provenance, measured results and limitations. The published benchmark tables have not been reproduced. No images, pretrained weights or checkpoints are redistributed.

## Quick start

Use Python 3.11 in a fresh environment. The core workflow accepts precomputed embeddings and needs no image dependencies.

~~~sh
python -m pip install -c constraints-py311.txt -e ".[test]"
python -m pytest -q
python -m freebridge synthetic data/toy.npz
python -m freebridge run data/toy.npz runs/toy --seeds 0 --updates 300 --batch 64 --width 64 --steps 10 --nfe 20 --samples 512 --threads 1 --end-weight 500 --save-paths 8
~~~

This small 2D check deliberately increases the endpoint weight to make motion easy to verify. It uses two Gaussian target populations. Each run writes to a new or empty directory. Use `python -m freebridge run --help` to see the controls.

## From microscopy images to trajectories

Install the optional dependencies in the same environment. The image pipeline uses Cellpose 3 and torchvision, whose pretrained weights are downloaded on first use. The subset script requires curl with HTTP range support.

~~~sh
python -m pip install -c constraints-py311.txt -e ".[images,test]"
python scripts/bbbc021_subset.py
python -m freebridge.images data/bbbc021/fields.csv data/bbbc021.npz
python -m freebridge run data/bbbc021.npz runs/bbbc --updates 3 --save-paths 4
~~~

This command runs a short integration check. Choose the number of Adam updates explicitly for larger experiments. The paper does not give a training duration. The default run uses seeds 0, 1 and 2, generating 5,000 samples per condition and seed. CPU and CUDA are supported by the code. Only CPU was tested here.

* `inputs.json` records feature file SHA-256, sample counts, device and versions.
* Each seed directory contains `config.json`, `train.jsonl`, `bridge.pt` and `metrics.json`. The log contains unweighted endpoint and support terms. A disabled support term logs zero.
* `paths-<id>.npz` stores the first requested paths in `z[11, N, D]`, plus `condition` and `times`. IDs follow the checkpoint's sorted names. Paths are opt-in to limit disk use.
* `summary.json` gives per-metric means, medians and population standard deviations across seeds. Use means for the Table 1 protocol and medians for Table 2.

Re-evaluate a saved drift with a different inference budget, or sample directly from an array of controls without any treated observations.

~~~sh
python -m freebridge evaluate data/bbbc021.npz runs/nfe100 --checkpoint runs/bbbc/0/bridge.pt --nfe 100 --samples 5000
python -c "import numpy as np; a=np.load('data/bbbc021.npz'); np.save('data/controls.npy',a['z'][(a['condition']=='control') & (a['split']=='test')][:8])"
python -m freebridge.sample runs/bbbc/0/bridge.pt data/controls.npy taxol@0.3 runs/sample.npz --seed 7
~~~

## Bring your own data

**Images.** Use one CSV row per field with relative paths to registered, single-plane TIFFs. The optional `mask` column accepts an integer instance map with 0 as background. Leave it empty to run Cellpose. Supply a consistent three-channel mapping for each dataset. The BBBC021 example assigns actin, tubulin and DAPI to red, green and blue.

~~~csv
split,condition,moa,red,green,blue,mask
train,control,,a1.tif,a2.tif,a3.tif,
train,drug@dose,class_A,b1.tif,b2.tif,b3.tif,b_mask.tif
test,control,,c1.tif,c2.tif,c3.tif,
test,drug@dose,class_A,d1.tif,d2.tif,d3.tif,
~~~

**Embeddings.** Prepare a single NumPy NPZ file. Use ordinary Unicode arrays for metadata. Object arrays requiring pickle are rejected.

| Key | Shape | Meaning |
| --- | --- | --- |
| `z` | N × D | Finite embeddings in one frozen coordinate system |
| `condition` | N | Literal `control` or a perturbation identifier, optionally including dose |
| `split` | N | `train` or `test` |
| `field` | N | Optional unique source field ID to check split leakage |
| `moa` | N | Optional class label per treatment, blank for unknown |

Each group needs at least one training cell and two test cells. Use independent wells, plates or replicates for a serious evaluation. Define cell types and batches consistently. Run separately for populations requiring different control pools. RxRx1 and JUMP require user-prepared manifests or embeddings and a documented channel and split policy. The code does not infer those choices. Embeddings are held in RAM. Exact leave-one-out calibration is quadratic in the number of training cells in each bank, with blocked distance computation.

## Reading the code

Start with `train_step` for a single Adam update or `Objective.__call__` for the mathematics. The [CLI](freebridge/cli.py) handles seeds, checkpoint selection and reports. Here B counts cells in the batch, D is the feature dimension, and K counts integration steps.

| Paper | Code in execution order | Inputs and outputs |
| --- | --- | --- |
| §2.2, Eqs. 1–2 | [images.py](freebridge/images.py) · `field_samples` → `embed` → `export_embeddings` | 96 × 96 crops → frozen ResNet-50 → one 2,048-vector per cell |
| §2.5 | [data.py](freebridge/data.py) · `Cells.batch` | Draw one condition, independent source and shuffled target batches `[B,D]`, and condition IDs `[B]` |
| §2.6 | [train.py](freebridge/train.py) · `train` → `train_step` | Compute loss, backpropagate through the whole path and take one Adam step |
| Eq. 11 | [dynamics.py](freebridge/dynamics.py) · `Drift.forward` and `euler_maruyama` | Each interval yields the current state, velocity and next state, all `[B,D]` |
| Eqs. 9, 12 | [bridge.py](freebridge/bridge.py) · `Objective`, `nearest_sq` and `endpoint_loss` | Score each left endpoint against the real bank `[2B,D]`. Score the generated terminal batch separately |
| §3.1, Table 2 | [sample.py](freebridge/sample.py) · `observed_states` | Stream 11 evenly spaced states from the same solver for inference and evaluation |
| §3.1, Tables 1–3 | [metrics.py](freebridge/metrics.py) · `evaluate` | Score nine interior states per path for feasibility and use final states for FID, KID and MoA |

### Following one training batch

After creating `data/toy.npz` in the quick start, run this example from the project root. Set a breakpoint inside the loop in `Objective.__call__` to inspect any interval.

~~~python
import torch
from freebridge.bridge import Objective
from freebridge.data import Cells
from freebridge.dynamics import Drift

torch.manual_seed(0)
cells = Cells("data/toy.npz")
source, target, condition_ids = cells.batch(8, "cpu", torch.Generator().manual_seed(1))
model = Drift(dim=source.shape[1], conditions=len(cells.names), width=64)
objective = Objective(steps=10, sigma=0.1, bank_weight=0.5)
terms = objective(model, source, target, condition_ids)
terms["loss"].backward()
print({key: value.item() for key, value in terms.items()})
~~~

In Eq. 12 the time average over K intervals supplies the factor Δt = 1/K. The control term already includes 1/(2σ²). The logged support and endpoint terms are unweighted. Their sum with the control term is computed as

~~~python
loss = control + bank_weight * support + end_weight * endpoint
~~~

Use `--steps` for training and `--nfe` for inference. Both default to 50. The default MLP has five hidden layers of width 512 and one output layer of width D. Training uses Adam at 0.0003 and batches of 256. Existing `bridge.pt` files and imports of `Drift` and `integrate` from `freebridge.bridge` remain supported.

### Choices left open by the text

* **State.** Per-channel 1st to 99.8th percentile scaling, Cellpose cyto3 with diameter 40 and red/blue cytoplasm/nucleus channels, centered masked crops with zero padding, torchvision ImageNet-1K V2 weights and ImageNet normalization at native crop size. Supply `--weights` to load a local ResNet-50 state dictionary.
* **Drift.** Six layers count the output. The MLP uses SiLU, a 32-dimensional condition embedding, scalar time and six sine/cosine frequency pairs. Defaults σ = 0.1 and 50 inference steps are implementation choices informed by Fig. 4. The noise-axis labels differ between columns of metrics in that figure.
* **Endpoint.** Eq. 12 names the endpoint loss without a formula. The default is the batch mean of squared Euclidean errors against shuffled targets, multiplied by `--end-weight` (1 by default). Independent squared-error pairing favors the conditional mean and can suppress dispersion. The relative weight matters because the control term scales with 1/(2σ²). The alternative `--endpoint energy` uses the permutation-invariant energy distance. Neither choice establishes the authors' precise endpoint objective.
* **Endpoint evaluation.** FID here is squared Gaussian Wasserstein distance in the fixed embedding space. KID is raw unbiased cubic-kernel MMD² with up to 1,000 examples per side and ten random subsets when subsampling. The real pool retains its original class frequencies. Generated counts are balanced. The paper specifies no image decoder or complete evaluation feature pipeline. No pixel reconstructions or Inception features are inferred. Scores need not match the paper's scale.
* **Support.** For each condition, calibrate a distance radius on the training controls and corresponding training targets using the 95th percentile of leave-one-out nearest-neighbor distances. Override with `--quantile` or `--radius`. Record 11 evenly spaced times and score the nine interior states only. R_viol is the fraction beyond the radius. E_feas is the mean squared distance to that training bank. The paper does not define the radius or an explicit E_feas formula.
* **MoA.** Fit a logistic regression on annotated real training targets. Measure the fraction of generated samples assigned the expected class, macro-averaged over conditions. Omit the score if labels are incomplete at condition level or fewer than two classes are available.

## Ablations and sensitivity

Keep inputs and seeds fixed across comparisons. Use a separate output directory per setting.

| Experiment | Controls |
| --- | --- |
| Table 2, support | Train with `--bank-weight 0`, `0.3` and `0.5` |
| Table 3, no pairing | Train with `--endpoint energy`. This also changes the terminal loss |
| Table 3, no segmentation | Re-encode the same manifest with `--tiles` to use non-overlapping 96 × 96 field tiles |
| Fig. 4 | Retrain for each `--sigma` or `--bank-weight`. Reuse a checkpoint to vary `--nfe` across 20, 50 and 100 |

The ablations are executable options. There are no reproduced baseline scores for PhenDiff, IMPA or CellFlux.

## Sources

The method specification is [arXiv:2606.11286v1](https://arxiv.org/pdf/2606.11286v1). The integration data come from [Broad Bioimage Benchmark Collection BBBC021](https://bbbc.broadinstitute.org/BBBC021). Follow the dataset's attribution and usage terms. The subset is for software validation only.
