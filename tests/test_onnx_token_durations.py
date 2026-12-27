"""Run with KOKORO_Q8_MODEL set to exercise the exact release graph too."""

import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import onnx
except ModuleNotFoundError:
    raise unittest.SkipTest("Token duration export requires the optional onnx package")

from examples import onnx_token_durations as durations


class TestTokenDurations(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "source.onnx"
        self.destination = self.source.with_name("timed.onnx")

    def test_rejects_other_exports_before_parsing(self):
        self.source.write_bytes(b"unexpected model")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            durations.export(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_small_graph(self):
        # Stand in for the two values we need, without downloading weights.
        waveform = onnx.helper.make_tensor_value_info("waveform", onnx.TensorProto.FLOAT, [1, "n"])
        frames = onnx.helper.make_tensor_value_info(
            "/encoder/Gather_output_0", onnx.TensorProto.INT64, ["sequence_length"]
        )
        graph = onnx.helper.make_graph([], "fixture", [waveform, frames], [waveform])
        data = onnx.helper.make_model(graph).SerializeToString()
        with patch.object(durations, "MODEL_SHA256", sha256(data).hexdigest()):
            self.check_export(data)

    @unittest.skipUnless(os.getenv("KOKORO_Q8_MODEL"), "Set KOKORO_Q8_MODEL for the release graph")
    def test_quantized_model(self):
        self.check_export(Path(os.environ["KOKORO_Q8_MODEL"]).read_bytes())

    def check_export(self, data):
        self.source.write_bytes(data)
        durations.export(self.source, self.destination)
        timed = self.destination.read_bytes()
        model = onnx.load_from_string(timed)
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual([v.name for v in model.graph.output], ["waveform", "pred_dur"])
        tensor = model.graph.output[-1].type.tensor_type
        self.assertEqual(tensor.elem_type, onnx.TensorProto.INT64)
        self.assertEqual([dim.dim_param for dim in tensor.shape.dim], ["sequence_length"])
        alias = model.graph.node[-1]
        self.assertEqual(alias.op_type, "Identity")
        self.assertEqual(list(alias.input), ["/encoder/Gather_output_0"])
        self.assertEqual(list(alias.output), ["pred_dur"])
        del model.graph.node[-1]
        del model.graph.output[-1]
        self.assertEqual(model.SerializeToString(), data)

        for path in (self.source, self.destination):
            with self.assertRaises(FileExistsError):
                durations.export(self.source, path)
        self.assertEqual(self.source.read_bytes(), data)
        self.assertEqual(self.destination.read_bytes(), timed)
