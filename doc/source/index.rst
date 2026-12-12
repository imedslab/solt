.. SOLT documentation master file, created by
   sphinx-quickstart on Fri Sep  7 13:50:44 2018.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to solt's documentation!
================================

**solt** is a data augmentation library, which treats a training sample as a whole: arbitrary amount of images,
segmentation masks, distance maps (e.g. signed distance fields), keypoints, bounding boxes
and data labels go through the same pipeline, and every transform keeps them consistent.
It has OpenCV in its back-end and gives PyTorch tensors.

Features
--------
* One container for all the items of a sample, with clear errors for what a transform cannot handle.
* Elastic transforms (thin-plate spline) for images, masks, keypoints and bounding boxes.
* Geometric transformations fusion: a series of them is applied as one warp.
* Serialization of pipelines to JSON and YAML for reproducibility.
* Support of any Computer Vision task.
* Easy extendability, interfacing with other libraries.
* High parametrization.
* 100% code coverage.

How to install
--------------
The most recent stable version is available in pip:

::

   pip install solt

You can also fetch the most fresh changes from our GitHub repository:

::

   pip install -U git+https://github.com/imedslab/solt.git



.. toctree::
   :hidden:

   self

.. toctree::
   :maxdepth: 3
   :caption: Modules:

   modules

.. toctree::
   :maxdepth: 1
   :caption: Examples:

   Basics_of_solt
   Instance_segmentation
   Distance_maps
   Keypoints
   Bounding_boxes
   Elastic_transforms
