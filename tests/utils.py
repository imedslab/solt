import numpy as np
import solt.core as slc
import solt.transforms as slt


def gen_gs_img_black_edge(h, w):
    img = np.ones((h, w, 1))
    img[:, 0] = 0
    img[:, -1] = 0
    img[0, :] = 0
    img[-1, :] = 0
    return img.astype(np.uint8) * 255


def assert_data_containers_equal(dc, dc_new):
    assert dc_new.data_format == dc.data_format
    for d1, d2 in zip(dc_new.data, dc.data):
        if isinstance(d1, np.ndarray):
            np.testing.assert_array_equal(d1, d2)
        elif isinstance(d1, slc.Keypoints):
            assert d1.height == d2.height and d1.width == d2.width
            np.testing.assert_array_equal(d1.data, d2.data)
        else:
            assert d1 == d2


class ConditionalFlip(slt.ConditionalFlip):
    """``ConditionalFlip`` with a rule, which holds for every mask with a non-zero pixel or an image-only container,
    so that the generic tests, which create every transform without arguments, can create it. Not registered."""

    def __init__(self, p=0.5, axis=0, when_any=(({"mask": 1, "labels": [1]},),), data_indices=None):
        super().__init__(p=p, axis=axis, when_any=[list(rule) for rule in when_any], data_indices=data_indices)

    def holds(self, data):
        # The containers of the generic tests have no masks sometimes
        return len(data) < 2 or super().holds(data)


def other_padding(padding):
    return "r" if padding == "z" else "z"


def rotate_30(**kwargs):
    return slt.Rotate(angle_range=(30, 30), p=1, **kwargs)
