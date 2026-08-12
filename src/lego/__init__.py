"""LEGO: Leveled Language Gaussian Splatting."""

from ._paths import REPO_ROOT, bootstrap_third_party

bootstrap_third_party()

__all__ = ["REPO_ROOT"]
__version__ = "0.1.0"
