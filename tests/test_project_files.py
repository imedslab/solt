"""Checks of the files around the library: README, dependencies, benchmark and workflows."""

import ast
import pathlib
import re
import tomllib

import numpy as np
import pytest
import yaml

import solt
import solt.transforms as slt

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Names of the distributions, which differ from the names of their modules
MODULE_NAMES = {"opencv-python-headless": "cv2", "pyyaml": "yaml"}


def _imported_modules(directory):
    modules = set()
    for path in directory.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules


def test_readme_example_returns_the_augmented_data():
    blocks = re.findall(r"^```[^\n]*\n(.*?)^```", (ROOT / "README.md").read_text(), flags=re.M | re.S)
    namespace = {
        "solt": solt,
        "slt": slt,
        "img": np.zeros((300, 300, 3), np.uint8),
        "mask": np.zeros((300, 300), np.uint8),
    }
    examples = [block for block in blocks if "stream" in block]
    assert examples

    for block in examples:
        exec(block, namespace)
        for name in ("img_aug", "mask_aug"):
            assert not isinstance(namespace[name], str), f"{name} is the key of a dict, not the augmented data"


def test_every_runtime_dependency_is_imported():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    names = [re.match(r"[A-Za-z0-9._-]+", dependency).group() for dependency in project["dependencies"]]
    unused = {name for name in names if MODULE_NAMES.get(name, name) not in _imported_modules(ROOT / "solt")}
    assert unused == set()


@pytest.mark.parametrize(
    "removed_api",
    [
        r"\bpkg_resources\b",  # removed from setuptools
        r"\.applymap\(",  # removed in pandas 3
        r"\bToTensor\b(?=.*albumentations)|^from albumentations\.pytorch import ToTensor$",  # now ToTensorV2
    ],
    ids=["pkg_resources", "pandas_applymap", "albumentations_to_tensor"],
)
def test_benchmark_does_not_use_removed_apis(removed_api):
    found = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "benchmark").rglob("*.py")
        if re.search(removed_api, path.read_text(), flags=re.M)
    ]
    assert found == []


def _workflow(name):
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def test_release_checks_that_the_tag_matches_the_version():
    steps = _workflow("prod-release.yaml")["jobs"]["build-and-publish"]["steps"]
    checks = [
        step
        for step in steps
        if "__version__" in step.get("run", "") and re.search(r"tag_name|GITHUB_REF_NAME", str(step))
    ]
    assert checks, "No step compares the release tag with solt.__version__"


def test_documentation_is_rebuilt_when_the_docstrings_change():
    # PyYAML reads the key "on" as the boolean True
    paths = _workflow("update-docs.yaml")[True]["push"]["paths"]
    assert "solt/**" in paths
