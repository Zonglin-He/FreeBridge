# BBBC021 software integration check

The run exercises image acquisition, Cellpose segmentation, frozen feature extraction, drift optimization, stochastic inference and evaluation. **Three Adam updates per seed are insufficient to establish benchmark performance.** The MoA result is close to chance for two balanced generated classes.

## Data selection

The [subset script](../scripts/bbbc021_subset.py) reads the Broad [BBBC021](https://bbbc.broadinstitute.org/BBBC021) image and MoA metadata and requests selected TIFF entries from the Week1_22123 archive. Each field has actin, tubulin and DAPI channels. The first and second sites of each well serve as train and test respectively. This split shares wells and a plate across train and test. It cannot establish generalization across wells, plates, compounds or doses.

| Well | Group | Training instances | Test instances |
| --- | --- | ---: | ---: |
| B02 | DMSO control | 227 | 187 |
| E04 | nocodazole@1 | 65 | 53 |
| B11 | taxol@0.3 | 58 | 49 |
| **Total** | | **350** | **289** |

The 5,000 generated samples for each condition reuse the 187 held-out controls with replacement and fresh Brownian noise. The two real target populations contain only 53 and 49 cells. The resulting 30,000 simulated trajectories across three seeds are dependent on the same small collection of observed cells.

## Execution

Run the microscopy commands from the [project README](../README.md). The recorded run used a local copy of the torchvision V2 weights via `--weights data/resnet50-11ad3fa6.pth` and four CPU threads. The actual training command was

~~~sh
python -m freebridge run data/bbbc021.npz runs/bbbc --updates 3 --save-paths 4
~~~

| Quantity | Across three seeds |
| --- | ---: |
| Pooled latent FID, mean | 287.5271 |
| Macro latent FID, mean | 366.3711 |
| Pooled raw KID, mean | 0.075758 |
| Macro raw KID, mean | 0.115422 |
| Linear probe accuracy, mean | 49.97% |
| Support violation fraction, median | 0.090889 |
| Mean squared nearest support distance, median | 312.2534 |

The radius depends on the condition and training bank. An untrained drift close to identity can score well on this check because the bank contains controls. There is no comparison to a zero-support-weight baseline here. These scores do not establish a support-regularization benefit or biological trajectory accuracy.

See [input counts and digest](bbbc/inputs.json), [aggregate statistics](bbbc/summary.json), and the seed directories [0](bbbc/0), [1](bbbc/1) and [2](bbbc/2). Each contains its model settings, loss history and per-condition measurements. The tests recompute the aggregate statistics and check the loss decomposition from the logs.

## Environment

The recorded CPU run used Windows, Python 3.13.5, PyTorch 2.8.0+cpu, torchvision 0.23.0, NumPy 2.3.3, scikit-learn 1.6.1 and Cellpose 3.1.1.2. This environment inherited NumPy from the host and exceeded Cellpose's declared NumPy upper bound. For a fresh installation use [the Python 3.11 constraints](../constraints-py311.txt), which respect that bound. Preprocessing, floating-point reductions and random draws can vary with software and hardware.

Re-extracting all six fields in a fresh Python 3.11.15 environment with NumPy 1.26.4 and the constrained stack produced an identical NPZ file. Its SHA-256 matched [inputs.json](bbbc/inputs.json). All 15 tests passed in that environment.

| File | SHA-256 in the recorded run |
| --- | --- |
| ResNet-50 V2 | `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` |
| Cellpose cyto3 | `2dc3087a8abd7da46d1ab0ddd5824639933cc3ff63b382af3fa1939a392db93c` |
