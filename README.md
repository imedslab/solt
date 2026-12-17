![slide](doc/source/_static/logo.png)
--------------------------------------------------------------------------------
[![PyPI version](https://badge.fury.io/py/solt.svg)](https://badge.fury.io/py/solt)
[![CI/CD Pipeline](https://github.com/imedslab/solt/actions/workflows/prod-release.yaml/badge.svg)](https://github.com/imedslab/solt/actions/workflows/prod-release.yaml)
[![codecov](https://codecov.io/gh/imedslab/solt/branch/master/graph/badge.svg?token=tEqWMIZSrW)](https://codecov.io/gh/imedslab/solt)
[![License](https://img.shields.io/badge/license-MIT-brightgreen.svg?style=flat)](LICENSE)
[![DOI](https://zenodo.org/badge/143310844.svg)](https://zenodo.org/badge/latestdoi/143310844)

## Description
A data augmentation library for Deep Learning that treats a training sample as a whole: images, segmentation masks,
distance maps (e.g. signed distance fields), keypoints, bounding boxes, and labels go through the same pipeline
together, and every transform keeps them consistent with each other. OpenCV is in its backend, and the result
is ready for PyTorch.
Full auto-generated docs and examples are available at [https://imedslab.github.io/solt/](https://imedslab.github.io/solt/).

## Features

- Images, masks, distance maps, keypoints, bounding boxes and labels, several of each at the same time, in one container.
  A transform that cannot handle an item type raises a clear error instead of silently leaving it out of sync
- Elastic transforms (`ThinPlateSpline`) that move images, masks, keypoints and boxes together
- Pipelines: streams, random selection of transforms, and fusion of consecutive geometric transforms into one warp
- Serialization of the whole pipeline to JSON and YAML, and back
- Tensors for PyTorch out of the box, safe for the `DataLoader` workers
- Error messages, which name the argument and the value
- Documentation with runnable notebooks, easy to extend, 100% code coverage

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
    solt.Stream([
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

## Choosing transforms and augmenting only some of the data

A stream applies all of its transforms by default. With `n`, it applies `n` of them, chosen at random (with the
probabilities `probs`, uniformly otherwise), and with `condition`, it applies only to the data, for which the
condition holds, passing the rest on as it is. The conditions are in `solt.conditions`: `LabelIn` (a named label is
one of the values), `MaskHas` (a mask has enough pixels of some classes), and `AllOf`, `AnyOf` and `NoneOf`, which
combine them. The labels are named in the dict of the data, and come back out of the stream the same way:

```
from solt.conditions import AllOf, LabelIn, MaskHas, NoneOf

lateral = LabelIn('view', ['lateral'])
stream = solt.Stream([
    slt.Crop((256, 256), crop_mode='r'),
    # Any of the eight square orientations, for the lateral views only
    solt.Stream([
        slt.Flip(axis=0),
        slt.Flip(axis=1),
        slt.Rotate90(k=1),
    ], condition=lateral),
    # Upside down, for the other views, when the crop shows class 3 of the mask
    solt.Stream([slt.Flip(axis=0)], condition=AllOf([NoneOf([lateral]), MaskHas(1, [3], min_pixels=500)])),
    # One of two intensity changes
    solt.Stream([slt.GammaCorrection(gamma_range=0.5, p=1), slt.Blur(p=1)], n=1),
])

result = stream({'image': img, 'mask': mask, 'labels': {'view': 'lateral', 'kl': 2}})
result['labels']  # {'view': 'lateral', 'kl': 2}
```

A mask is referred to by its position among all the items, like `data_indices` (the mask above is the item 1). In a
config, a condition is written as a transform is, `{name: parameters}`, and the combinations take a list:

```yaml
stream:
  condition:
    all_of:
      - none_of:
          - label_in: {name: view, values: [lateral]}
      - mask_has: {item: 1, classes: [3], min_pixels: 500}
  transforms:
    - flip: {axis: 0}
```

Your own condition is a subclass of `Condition`, registered under its `serializable_name` (the conditions have
their own registry, apart from the transforms'), and usable in a config once its module is imported:

```
from solt.conditions import Condition

class KLAtLeast(Condition):
    serializable_name = 'kl_at_least'

    def __init__(self, grade):
        super().__init__()
        self.grade = grade  # kept under the name of the parameter, for to_dict

    def __call__(self, data):  # the DataContainer as the stream gets it; returns a bool
        return data.label('kl') >= self.grade

solt.Stream([slt.Flip(axis=0)], condition={'kl_at_least': {'grade': 2}})
```

Since 0.4.0, `Stream(..., n=...)` replaces `SelectiveStream`, and `Stream([Flip(...)], condition=...)` replaces
`ConditionalFlip`; their configs (`selective_stream`, `conditional_flip`) become `stream` with `n` or `condition`.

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
