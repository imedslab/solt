import cv2
import Augmentor as augmentor
import albumentations as albu
from albumentations.pytorch import ToTensorV2
import solt
import solt.transforms as slt
from torchvision import transforms as tv_transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _albumentations_tail():
    return [albu.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]


def _torchvision_tail():
    return [tv_transforms.ToTensor(), tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]


def _augmentor_pipeline(augmentor_ppl):
    return tv_transforms.Compose([augmentor_ppl.torch_transform()] + _torchvision_tail())


class BenchmarkTest:
    """A benchmark of a single transformation for all the libraries.

    All the libraries do the same work: the same transforms, in the same order, with the same probabilities
    (``self.probability``, which is 0.5 by default and 1 in the deterministic mode). A library, which has no
    equivalent of the transform, has no pipeline (``None``). The images are RGB ``uint8`` arrays for solt and
    albumentations and RGB Pillow images for torchvision and Augmentor.

    The pipelines are built in ``_build``, which is called again by ``set_deterministic``, since the probabilities
    are baked into the pipelines.
    """

    def __init__(self, img_size=256):
        self.img_size = img_size
        self.albumentations_pipeline: albu.Compose or None = None
        self.solt_pipeline: solt.Stream or None = None
        self.torchvision_pipeline: tv_transforms.Compose or None = None
        self.augmentor_pipeline: tv_transforms.Compose or None = None
        self.probability = 0.5

    def _build(self):
        raise NotImplementedError

    def __str__(self):
        return self.__class__.__name__

    def is_supported_by(self, library):
        if getattr(self, f"{library}_pipeline", None) is not None:
            return True
        else:
            return False

    def set_deterministic(self, val=True):
        """Makes all the random decisions about whether to apply a transform certain (p=1), or resets them to 0.5."""
        self.probability = 1 if val else 0.5
        self._build()

    def run(self, library, imgs):
        transform = getattr(self, f"{library}_pipeline")
        for img in imgs:
            if library == "albumentations":
                transform(image=img)
            elif library == "solt":
                transform(img, return_torch=True, normalize=True)
            else:
                transform(img)


class HorizontalFlip(BenchmarkTest):
    def __init__(self, img_size=256):
        super(HorizontalFlip, self).__init__(img_size)
        self._build()

    def _build(self):
        self.solt_pipeline = slt.Flip(p=self.probability, axis=1)

        self.albumentations_pipeline = albu.Compose([albu.HorizontalFlip(p=self.probability)] + _albumentations_tail())

        self.torchvision_pipeline = tv_transforms.Compose(
            [tv_transforms.RandomHorizontalFlip(p=self.probability)] + _torchvision_tail()
        )

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.flip_left_right(probability=self.probability)
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)


class VerticalFlip(BenchmarkTest):
    def __init__(self, img_size=256):
        super(VerticalFlip, self).__init__(img_size)
        self._build()

    def _build(self):
        self.solt_pipeline = slt.Flip(p=self.probability, axis=0)

        self.albumentations_pipeline = albu.Compose([albu.VerticalFlip(p=self.probability)] + _albumentations_tail())

        self.torchvision_pipeline = tv_transforms.Compose(
            [tv_transforms.RandomVerticalFlip(p=self.probability)] + _torchvision_tail()
        )

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.flip_top_bottom(probability=self.probability)
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)


class RotateAny(BenchmarkTest):
    def __init__(self, img_size=256):
        super(RotateAny, self).__init__(img_size)
        self._build()

    def _build(self):
        self.solt_pipeline = slt.Rotate(angle_range=(0, 20), p=self.probability, padding="z")

        self.albumentations_pipeline = albu.Compose(
            [albu.Rotate(limit=(0, 20), p=self.probability, border_mode=cv2.BORDER_CONSTANT, fill=0)]
            + _albumentations_tail()
        )

        # RandomRotation always rotates, hence RandomApply gives it the same probability as in the other libraries
        self.torchvision_pipeline = tv_transforms.Compose(
            [tv_transforms.RandomApply([tv_transforms.RandomRotation(degrees=(0, 20), fill=0)], p=self.probability)]
            + _torchvision_tail()
        )

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.rotate(probability=self.probability, max_left_rotation=0, max_right_rotation=20)
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)


class Crop(BenchmarkTest):
    def __str__(self):
        return f"{self.__class__.__name__}{self.crop_size}"

    def __init__(self, crop_size, img_size=256):
        super(Crop, self).__init__(img_size)
        self.crop_size = crop_size
        self._build()

    def _build(self):
        crop_size = self.crop_size

        self.solt_pipeline = slt.Crop(crop_size, crop_mode="r")

        self.albumentations_pipeline = albu.Compose(
            [albu.RandomCrop(height=crop_size, width=crop_size)] + _albumentations_tail()
        )

        self.torchvision_pipeline = tv_transforms.Compose([tv_transforms.RandomCrop(crop_size)] + _torchvision_tail())

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.crop_random(probability=1, percentage_area=crop_size / float(self.img_size))
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)


class Pad(BenchmarkTest):
    """Pads the image (``img_size`` x ``img_size``) with zeros to the size ``pad`` x ``pad``, centered."""

    def __str__(self):
        return f"{self.__class__.__name__}{self.pad}"

    def __init__(self, pad, img_size=256):
        super(Pad, self).__init__(img_size)
        self.pad = pad
        self._build()

    def _build(self):
        pad = self.pad

        # solt pads to the given size, as albumentations does. torchvision pads by the given number of pixels on
        # every side, so it gets the same amounts as solt: (pad - size) // 2 on the left/top, the rest on the
        # right/bottom
        total = max(pad - self.img_size, 0)
        before = total // 2
        tv_padding = (before, before, total - before, total - before)

        self.solt_pipeline = slt.Pad(pad)

        self.albumentations_pipeline = albu.Compose(
            [albu.PadIfNeeded(min_height=pad, min_width=pad, border_mode=cv2.BORDER_CONSTANT, fill=0)]
            + _albumentations_tail()
        )

        self.torchvision_pipeline = tv_transforms.Compose([tv_transforms.Pad(tv_padding)] + _torchvision_tail())


class VHFlipRotateCrop(BenchmarkTest):
    def __init__(self, img_size=256):
        super(VHFlipRotateCrop, self).__init__(img_size)
        self._build()

    def _build(self):
        self.solt_pipeline = solt.Stream(
            [
                slt.Flip(p=self.probability, axis=0),
                slt.Flip(p=self.probability, axis=1),
                slt.Rotate(angle_range=(0, 20), p=self.probability, padding="z"),
                slt.Crop(224, crop_mode="r"),
            ]
        )

        self.albumentations_pipeline = albu.Compose(
            [
                albu.VerticalFlip(p=self.probability),
                albu.HorizontalFlip(p=self.probability),
                albu.Rotate(limit=(0, 20), p=self.probability, border_mode=cv2.BORDER_CONSTANT, fill=0),
                albu.RandomCrop(height=224, width=224),
            ]
            + _albumentations_tail()
        )

        self.torchvision_pipeline = tv_transforms.Compose(
            [
                tv_transforms.RandomVerticalFlip(p=self.probability),
                tv_transforms.RandomHorizontalFlip(p=self.probability),
                tv_transforms.RandomApply([tv_transforms.RandomRotation(degrees=(0, 20), fill=0)], p=self.probability),
                tv_transforms.RandomCrop(224),
            ]
            + _torchvision_tail()
        )

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.flip_top_bottom(probability=self.probability)
        _augm_ppl.flip_left_right(probability=self.probability)
        _augm_ppl.rotate(probability=self.probability, max_left_rotation=0, max_right_rotation=20)
        _augm_ppl.crop_random(probability=1, percentage_area=224 / float(self.img_size))
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)


class HFlipCrop(BenchmarkTest):
    def __init__(self, img_size=256):
        super(HFlipCrop, self).__init__(img_size)
        self._build()

    def _build(self):
        self.solt_pipeline = solt.Stream([slt.Flip(p=self.probability, axis=1), slt.Crop(224, crop_mode="r")])

        self.albumentations_pipeline = albu.Compose(
            [albu.HorizontalFlip(p=self.probability), albu.RandomCrop(height=224, width=224)] + _albumentations_tail()
        )

        self.torchvision_pipeline = tv_transforms.Compose(
            [tv_transforms.RandomHorizontalFlip(p=self.probability), tv_transforms.RandomCrop(224)]
            + _torchvision_tail()
        )

        _augm_ppl = augmentor.Pipeline()
        _augm_ppl.flip_left_right(probability=self.probability)
        _augm_ppl.crop_random(probability=1, percentage_area=224 / float(self.img_size))
        self.augmentor_pipeline = _augmentor_pipeline(_augm_ppl)
