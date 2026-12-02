"""Compatibility namespace for the former package name.

New code should import from :mod:`vector_receiver`.
"""

from vector_receiver.acquisition import Acquisition, acquire
from vector_receiver.plotting import save_acquisition_plots

from .receiver import snapshot_receiver

__all__ = ["Acquisition", "acquire", "save_acquisition_plots", "snapshot_receiver"]
