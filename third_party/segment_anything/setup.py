# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Modified for LEGO (2026): simplify packaging for the vendored inference-only installation.

from setuptools import find_packages, setup


setup(
    name="segment_anything",
    version="1.0",
    packages=find_packages(),
    python_requires=">=3.8",
)
