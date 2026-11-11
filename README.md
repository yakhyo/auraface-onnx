# AuraFace: Open-Source Face Recognition and Identity Preservation Models

[![Downloads](https://img.shields.io/github/downloads/yakhyo/auraface-onnx/total.svg?label=Downloads)](https://github.com/yakhyo/auraface-onnx/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> [!TIP]
> The models and functionality in this repository are **integrated into [UniFace](https://github.com/yakhyo/uniface)**, a unified face analysis library for Python.<br>
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers)

ONNX Runtime inference for [AuraFace](https://huggingface.co/fal/AuraFace-v1), a ResNet100 face recognition model released by fal under Apache-2.0, with face detection from [UniFace](https://github.com/yakhyo/uniface).

## Models

| Model | LFW | CFP-FP | AgeDB | CALFW | CPLFW | Size | ONNX | PyTorch |
| ----- | --- | ------ | ----- | ----- | ----- | ---- | ---- | ------- |
| ResNet100 | 99.65 | 95.19 | 96.10 | 94.70 | 90.93 | 249 MB | [Link](https://github.com/yakhyo/auraface-onnx/releases/download/weights/auraface_r100.onnx) | [Link](https://github.com/yakhyo/auraface-onnx/releases/download/weights/auraface_r100.pt) |

Accuracy figures are fal's, from the [model card](https://huggingface.co/fal/AuraFace-v1).

### Weight port

fal published the model as ONNX only. The weights here are ported from that file to PyTorch, and the ONNX is exported from the PyTorch weights:

```
fal glintr100.onnx  ->  state dict (.pt)  ->  onnx_export.py  ->  shipped .onnx
```

Both files reproduce fal's original to within 4e-5 on the embedding, checked on 96 real faces.

## Installation

```bash
pip install -r requirements.txt
bash download.sh  # Download model weights
```

Needs Python 3.11 or newer.

## Demo

![Face verification](assets/verification.jpg)

## Usage

### CLI

```bash
python main.py assets/img1.jpeg assets/img2.jpeg
```

### Python API

```python
from models import FaceRecognition

fr = FaceRecognition()
similarity = fr.compare('assets/img1.jpeg', 'assets/img2.jpeg')
is_same = fr.is_match('assets/img1.jpeg', 'assets/img2.jpeg', threshold=0.3)
```

Faces are detected with UniFace's `RetinaFace`. Pass `detector=` to use another UniFace detector.

The default threshold is 0.3, which gave 99.0% accuracy on the 1,000 LFW test pairs.

## PyTorch and export

[models/backbones.py](models/backbones.py) holds the IResNet-100 as a plain `nn.Module`.

```bash
pip install torch onnx
python onnx_export.py                            # .pt -> .onnx
python onnx_export.py --source glintr100.onnx    # start from fal's file
```

fal's export had folded the BatchNorm after each convolution into that convolution, so the convolutions here carry a bias. The network computes the same function but is not fal's training checkpoint.

## Notes

- Input is an aligned 112x112 face in RGB order, scaled to [-1, 1].
- The output is not normalised. `get_normalized_embedding` divides it by its L2 norm.
- fal does not name the datasets the model was trained on.
- Only the recognition model in fal's repository is AuraFace. The other files there are InsightFace's.

## Reference

- [AuraFace](https://huggingface.co/fal/AuraFace-v1): model card and original weights, with fal's [announcement](https://huggingface.co/blog/isidentical/auraface)
- [UniFace](https://github.com/yakhyo/uniface): face detection and alignment

## License

[Apache-2.0](LICENSE)
