![slide](doc/source/_static/logo.png)
--------------------------------------------------------------------------------
[![PyPI version](https://badge.fury.io/py/solt.svg)](https://badge.fury.io/py/solt)
[![CI/CD Pipeline](https://github.com/imedslab/solt/actions/workflows/prod-release.yaml/badge.svg)](https://github.com/imedslab/solt/actions/workflows/prod-release.yaml)
[![codecov](https://codecov.io/gh/imedslab/solt/branch/master/graph/badge.svg?token=tEqWMIZSrW)](https://codecov.io/gh/imedslab/solt)
[![License](https://img.shields.io/badge/license-MIT-brightgreen.svg?style=flat)](LICENSE)
[![DOI](https://zenodo.org/badge/143310844.svg)](https://zenodo.org/badge/latestdoi/143310844)

## Description
A data augmentation library for Deep Learning that supports images, segmentation masks, distance maps
(e.g. signed distance fields), keypoints, bounding boxes, and labels. 
Furthermore, SOLT is fast and has OpenCV in its backend. 
Full auto-generated docs and examples are available at [https://imedslab.github.io/solt/](https://imedslab.github.io/solt/).

## Features

- Support of Images, masks, distance maps, keypoints, and bounding boxes for all the transforms (including multiple items at the time)
- Fast and PyTorch-integrated
- Convenient and flexible serialization API
- Excellent documentation
- Easy to extend
- 100% Code coverage

## Examples
Images:
![Cats](examples/results/img_aug.png)
Images + Keypoints:
![Cats](examples/results/cats.png)
Medical Images + Binary Masks:
![Brain MRI](examples/results/brain_mri.png)
Medical Images + Multiclass Masks
![Knee MRI](examples/results/knee_mri.png)

E.g. the last row is generated using the following transforms stream.

```
stream = solt.Stream([
    slt.Rotate(angle_range=(-20, 20), p=1, padding='r'),
    slt.Crop((256, 256)),
    solt.SelectiveStream([
        slt.GammaCorrection(gamma_range=0.5, p=1),
        slt.Noise(gain_range=0.1, p=1),
        slt.Blur()    
    ], n=3)
])

result = stream({'image': img, 'mask': mask})
img_aug, mask_aug = result['image'], result['mask']
```

If you want to visualize the results, you need to modify the execution of the transforms:

```
img_aug, mask_aug = stream({'image': img, 'mask': mask}, return_torch=False).data
```

## Image channels and distance maps

Images have 1 or 3 channels: `HxW`, `HxWx1` or `HxWx3`. Any other number of channels raises a `ValueError`.
Masks have exactly one channel (`HxW` or `HxWx1`) and the dtype `uint8` or `uint16` (up to 255 or 65535 classes or
instances). Other dtypes (e.g. `bool`, `int64`, `float32`) raise a `TypeError`, and other numbers of channels a
`ValueError`: pass every channel as a separate mask (`'M'` item).

The height and the width of every item (images, masks, distance maps and the frame of keypoints and boxes) must be
at least 2 pixels. Images with a side of 1 pixel are not supported and raise a `ValueError`. The same applies to the
output of a transform, which is checked when it is converted to tensors.

A distance map (e.g. a signed distance field, see `solt.utils.mask_to_sdf`) is a floating point `HxW` or `HxWx1` array,
i.e. it has exactly one channel, and a distance map with more channels raises a `ValueError`. To augment several
labels, pass every label as a separate distance map (`'D'` item), e.g. `DataContainer((img, sdf0, sdf1), 'IDD')`.
As a helper, `mask_to_sdf` returns an `HxWxC` array for a multi-label `HxWxC` array, which you split yourself:
`[sdf[:, :, c] for c in range(sdf.shape[2])]`.

## Image and mask dtypes

Images and masks must be `numpy.ndarray` objects of the dtype `uint8` or `uint16`.
Other dtypes (e.g. `bool`, `int16`, `float32`) raise a `TypeError`. Distance maps, keypoints and labels are not affected.

## Image size, keypoints and padding

Rotation, shear, scaling and projection keep the size of the input, and cut off what leaves the frame. If the data
contains keypoints, the frame is recomputed from the transformed image instead, e.g. it grows for a rotation, so
that a rotated, sheared or scaled image keeps all its keypoints. The size of the output then differs from sample to sample, so it is recommended to
end the stream with a `Crop` (and a `Pad` before it, if the image can get smaller than the crop). Note that `Crop`
does not remove the keypoints, which it cuts off.

Translation keeps the size of the input in all cases: it moves the content and the keypoints together, and what
leaves the image is cut off.

Reflective padding (`padding='r'`) mirrors the objects of an image, and the mirrored copies would have no
annotations. Hence, SOLT raises an error, if it is used together with keypoints or bounding boxes.

## Reproducibility and multiprocessing

SOLT samples the random parameters of the transforms with Python's `random` module. With a PyTorch `DataLoader`:

* `num_workers=0`: `random.seed(...)` is enough to make the augmentations reproducible.
* `num_workers>0`: every worker process reseeds Python's `random` from the RNG of torch, so `random.seed(...)` alone
  is not enough. Call `torch.manual_seed(...)` as well:

```
import random
import torch

random.seed(42)
torch.manual_seed(42)
```

**macOS and `fork`.** OpenCV 5 child processes, which are created by `fork`, crash (segfault) if the parent process has
already called any OpenCV function, e.g. a sanity check of a pipeline with `num_workers=0` before a `DataLoader` with
`multiprocessing_context="fork"`. Use the default `spawn` context on macOS, i.e. do not set
`multiprocessing_context="fork"`, and keep the dataset and the pipeline picklable. Note that with `spawn` the code
that creates the `DataLoader` must be guarded by `if __name__ == "__main__":`.

**Threads.** Transforms keep the random parameters of the current call on the object, so a transform, or a `Stream`,
must not be called from several threads at the same time. Use one pipeline per thread (e.g. a `copy.deepcopy` of it).
The worker processes of the `DataLoader` are fine, since every process has its own copy of the pipeline.

## Installation
The most recent version is available in pip:
```
pip install solt
```
You can fetch the most fresh changes from this repository:
```
pip install git+https://github.com/imedslab/solt
```

## Benchmark

**The numbers below are old: they were measured with solt 0.1.9, albumentations 0.4.3, torchvision 0.5.0, Augmentor
0.2.8 and Python 3.7. They have not been re-measured with the current versions of the libraries, and the benchmark code
has changed since (it now makes all the libraries do the same work), so do not compare them with a new run.**

We propose a fair benchmark based on the refactored version of the one proposed by albumentations 
team. Still, here, we also convert the results into a PyTorch tensor and do the ImageNet normalization. The
following numbers (measured with solt 0.1.9) show the comparison between 
the libraries (number of images per second, the higher - the better):

|                |albumentations<br><small>0.4.3</small>|torchvision (Pillow-SIMD backend)<br><small>0.5.0</small>|augmentor<br><small>0.2.8</small>|solt<br><small>0.1.9</small>|
|----------------|:------------------------------------:|:-------------------------------------------------------:|:-------------------------------:|:--------------------------:|
|HorizontalFlip  |                 2253                 |                          2549                           |              2561               |          **3530**          |
|VerticalFlip    |                 2380                 |                          2557                           |              2572               |          **3740**          |
|RotateAny       |                 1479                 |                          1389                           |               670               |          **2070**          |
|Crop224         |                 2566                 |                          1966                           |              1981               |          **4281**          |
|Crop128         |                 5467                 |                          5738                           |              5720               |          **7186**          |
|Crop64          |                 9285                 |                          9112                           |              9049               |         **10345**          |
|Crop32          |                11979                 |                          10550                          |              10607              |         **12348**          |
|Pad300          |                 1642                 |                           109                           |                -                |          **2631**          |
|VHFlipRotateCrop|                 1574                 |                          1334                           |               616               |          **1889**          |
|HFlipCrop       |                 2391                 |                          1943                           |              1917               |          **3572**          |

Python and library versions of these measurements: Python 3.7.0 (default, Oct  9 2018, 10:31:47) [GCC 7.3.0], numpy 1.18.1, pillow-simd 7.0.0.post3, opencv-python 4.2.0.32, scikit-image 0.16.2, scipy 1.4.1.

The code was run on AMD Threadripper 1900. Please find the details about the benchmark and how to run it with the current versions [here](BENCHMARK.md).

## How to contribute
Follow the guidelines described [here](CONTRIBUTING.md). 

## Author
Aleksei Tiulpin, 
Research Unit of Health Sciences and Technology
Faculty of Medicine 
University of Oulu, Finland.

## How to cite
If you use SOLT and cite it in your research, please, 
don't hesitate to send an email to Aleksei Tiulpin. 
All the papers that use SOLT are listed [here](PAPERS.md). 

```
@misc{solt2019,
  author       = {Aleksei Tiulpin},
  title        = {SOLT: Streaming over Lightweight Transformations},
  month        = jul,
  year         = 2019,
  version      = {v0.1.9},
  doi          = {10.5281/zenodo.3702819},
  url          = {https://doi.org/10.5281/zenodo.3702819}
}
```

The BibTeX entry above refers to the archived release v0.1.9 on Zenodo (DOI above); the current version of the library is
in `solt.__version__`.

## License

SOLT is released under the [MIT License](LICENSE). See also the [disclaimer](DISCLAIMER).
