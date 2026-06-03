# Dataset Notes

The ACML paper evaluates three groups of datasets.

## Synthetic Suite

The synthetic datasets are produced by this repository:

| Dataset | Description |
| --- | --- |
| `Triplet4D` | line, disk, and ball manifolds under high overlap and covariance matching |
| `Ladder20D` | mixed intrinsic dimensions with strong mean suppression and trace matching |
| `Shapes32D` | ring, disk, line, and Gaussian components with a shared center |
| `IsoMix64D` | internally multimodal random-subspace clusters with different intrinsic dimensions |

## Empirical Suite

The empirical paper results use public or external benchmark datasets:

| Dataset | Representation in the paper |
| --- | --- |
| Brain | task-fMRI voxel time series from the HIDALGO benchmark |
| Protein | villin dihedral-angle features from the HIDALGO benchmark |
| Magic | UCI MAGIC gamma telescope descriptors |
| SMS | processed SMS text vectors from the cited processed-data source |
| Astero | asteroseismic summary features |
| ExtYB-F | Extended Yale B near-frontal grayscale faces |
| PaviaU | hyperspectral pixel spectra |
| SatImg | Landsat neighborhood features |
| ImgSeg | image-region descriptors |
| IndiPines | hyperspectral pixel spectra |

## Sanity-Check Suite

The sanity-check suite contains common benchmarks where classical feature-space
methods are already strong under the paper protocol: MNIST, Isolet, Pendigits,
STL-10 embeddings, HAR, and Botswana hyperspectral spectra.

## Label Use

Labels are never used for fitting, preprocessing, descriptor computation, or
model selection. They are used only after clustering to compute ARI.
