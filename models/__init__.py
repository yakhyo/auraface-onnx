# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from .auraface_onnx import AuraFace
from .recognition import FaceRecognition

# ONNX inference is torch-free. The PyTorch reference net needs torch, so import
# it from the submodule directly: `from models.backbones import IResNet100`.

__all__ = ['AuraFace', 'FaceRecognition']
