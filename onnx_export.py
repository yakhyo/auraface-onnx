# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Export the PyTorch AuraFace net (models/backbones.py) to ONNX.

The .pt weights are the source of truth; this produces the ONNX the inference
pipeline runs. The export is sanity-checked against its PyTorch reference.

Dev-only requirements (not in requirements.txt): pip install torch onnx

Usage: python onnx_export.py
       python onnx_export.py --source glintr100.onnx   # start from fal's file
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from models.backbones import IResNet100

WEIGHTS = Path(__file__).parent / "weights"
STATE_DICT = WEIGHTS / "auraface_r100.pt"
TARGET = WEIGHTS / "auraface_r100.onnx"

# ONNX operator -> the PyTorch tensors its inputs hold, in input order.
TENSORS = {
    "Conv": ("weight", "bias"),
    "Gemm": ("weight", "bias"),
    "PRelu": ("weight",),
    "BatchNormalization": ("weight", "bias", "running_mean", "running_var"),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the PyTorch AuraFace net to ONNX")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="fal's original glintr100.onnx. If given, its weights are saved to weights/ first",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    return parser.parse_args()


def module_path(node_name: str) -> str:
    """Turn an ONNX node name into the PyTorch module it was exported from.

    The exporter names a node after the modules around it, outermost first:
    `/layer1/layer1.0/downsample/downsample.0/Conv` is `layer1.0.downsample.0`.
    """
    path: list[str] = []
    for part in node_name.strip("/").split("/")[:-1]:
        if path and part.startswith(path[-1] + "."):
            path[-1] = part
        else:
            path.append(part)
    return ".".join(path)


def extract_weights(source: Path) -> None:
    """Read the weights out of fal's ONNX file into a PyTorch state dict.

    Every weight in the graph is used by exactly one node, and the node's name
    says which module it belongs to. The values are copied as they are.
    """
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(source).graph
    tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}

    state: dict[str, torch.Tensor] = {}
    used: set[str] = set()
    for node in graph.node:
        if node.op_type not in TENSORS:
            continue
        module = module_path(node.name)
        for suffix, name in zip(TENSORS[node.op_type], node.input[1:], strict=True):
            value = tensors[name]
            if node.op_type == "PRelu":
                value = value.reshape(-1)  # stored as (C, 1, 1) so it broadcasts over H and W
            state[f"{module}.{suffix}"] = torch.from_numpy(value.copy())
            used.add(name)

    unused = set(tensors) - used
    if unused:
        raise ValueError(f"weights in {source.name} that no layer claimed: {sorted(unused)[:5]}")

    net = IResNet100()
    missing, unexpected = net.load_state_dict(state, strict=False)
    # BatchNorm's step counter is the only tensor an ONNX file does not carry.
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise ValueError(f"state dict mismatch, missing {missing[:5]}, unexpected {unexpected[:5]}")

    torch.save(net.state_dict(), STATE_DICT)
    print(f"{source.name} -> {STATE_DICT.name} ({STATE_DICT.stat().st_size / 1e6:.1f} MB)")


@torch.no_grad()
def export(opset: int) -> None:
    net = IResNet100().eval()
    net.load_state_dict(torch.load(STATE_DICT, weights_only=True))

    dummy = torch.randn(1, 3, 112, 112)

    # Batch dim (dim 0) is dynamic on the input and the output, so several faces
    # can go through in one pass.
    torch.onnx.export(
        net,
        dummy,
        str(TARGET),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )

    # Sanity-check the export against the PyTorch reference before trusting it.
    session = ort.InferenceSession(str(TARGET), providers=["CPUExecutionProvider"])
    onnx_embedding = session.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.abs(onnx_embedding - net(dummy).numpy()).max())
    print(f"{TARGET.name} ({TARGET.stat().st_size / 1e6:.1f} MB), vs PyTorch max |diff| = {max_diff:.2e}")


def main() -> None:
    args = parse_arguments()
    if args.source:
        extract_weights(args.source)
    export(args.opset)


if __name__ == "__main__":
    main()
