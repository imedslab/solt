# Who is the fastest on the market?
We have conducted a fair benchmark of several augmentation libraries by 
comparing how many images they process per second. In this benchmark, we measured
the transform itself, as well as the conversion to `torch.Tensor`, and 
a subtraction of the ImageNet mean. 

Here is how you can run the benchmark yourself on a validation set from ImageNet resized to `256x256`:

```
export DATA_DIR="<PATH to ImageNet val>"
conda env create -f benchmark/augbench.yaml
conda activate augbench
pip install -U git+https://github.com/imedslab/solt.git
pip install -e benchmark
python -u -m augbench.benchmark -i 500 -r 20  --deterministic --markdown 
```

## What is measured

All the libraries do the same work in every test (see `benchmark/augbench/transforms.py`). The images are RGB
`uint8` arrays (solt, albumentations) or Pillow images (torchvision, Augmentor); a library, which has no equivalent of
a test, is marked with `-` (e.g. Augmentor has no padding).

* With `--deterministic`, every random choice about whether to apply a transform has the probability 1; otherwise, it
  is 0.5. Cropping always happens. The probabilities apply to the flips and to the rotations in all the libraries:
  `torchvision.RandomRotation` always rotates, so it is wrapped into `RandomApply` with the same probability.
* `VHFlipRotateCrop`: vertical flip, horizontal flip, rotation by an angle from 0 to 20 degrees, and a random crop of
  224x224.
* `Pad300`: the `256x256` image is padded with zeros to `300x300` (22 px on every side). `solt.Pad(300)` and
  `albumentations.PadIfNeeded` take the target size, while `torchvision.Pad` takes the number of pixels to add on every
  side, so it is given the amounts that solt computes. The default `torchvision.Pad(300)` would add 300 px on every
  side (the result would be `856x856`), which is a lot more work.

Note that the results published in the [README](README.md) were measured with solt 0.1.9 and an earlier version of the
benchmark: the benchmark code has been fixed since (the flag `--deterministic` is applied to the pipelines, and
the tests above do the same work in all the libraries), so a new run is not comparable with that table.
