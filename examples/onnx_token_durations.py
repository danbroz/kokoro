"""Add predicted token durations to a copy of Kokoro v1.0's q8 ONNX model."""

import argparse
from hashlib import sha256
from pathlib import Path

import onnx
from onnx import TensorProto, helper

# The internal tensor name and its meaning are specific to this exact export.
MODEL_SHA256 = "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478"


def export(source: Path, destination: Path) -> None:
    """Keep waveform first and append pred_dur, one frame count per input ID."""
    data = source.read_bytes()
    if sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Expected Kokoro v1.0 model_quantized.onnx with SHA-256 {MODEL_SHA256}")

    model = onnx.load_from_string(data)
    del data
    # Gather removes the batch axis after speed scaling, rounding and clipping.
    # Alias exactly what the alignment CumSum receives, without recomputing it.
    model.graph.node.append(helper.make_node(
        "Identity", ["/encoder/Gather_output_0"], ["pred_dur"]
    ))
    model.graph.output.append(helper.make_tensor_value_info(
        "pred_dur", TensorProto.INT64, ["sequence_length"]
    ))
    onnx.checker.check_model(model, full_check=True)

    with destination.open("xb") as output:
        onnx.save_model(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to model_quantized.onnx")
    parser.add_argument("destination", type=Path, help="New .onnx file to create")
    args = parser.parse_args()
    try:
        export(args.source, args.destination)
    except (ValueError, OSError) as error:
        parser.error(str(error))
