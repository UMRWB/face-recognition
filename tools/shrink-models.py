"""Development only. Turn the original ONNX models into the compact ones we ship.

    python tools/shrink-models.py <out dir> <calibration.bin> <recogniser.onnx> <shortlister.onnx> <detector.onnx> <liveness.onnx>

- recogniser: 8-bit weights and activations, about twice as fast on a CPU.
- the others: 8-bit or 16-bit weights that expand to float32 when loaded.

calibration.bin holds aligned 112x112 RGB face crops as raw bytes.
Needs: pip install onnx onnxruntime numpy
"""
import os
import sys

import numpy as np
import onnx
import onnx.version_converter
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


def optimised(src, tmp):
    """Fold constants and merge batch normalisation into convolutions."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = tmp
    options.log_severity_level = 3
    ort.InferenceSession(src, options, providers=["CPUExecutionProvider"])
    return onnx.version_converter.convert_version(onnx.load(tmp), 13)


def compact_weights(model, bits):
    """Store float weights as int8 (one scale per output channel) or float16.

    They are expanded by Cast and Mul nodes on constants, which the runtime
    evaluates once while loading, so inference still uses float32 weights.
    """
    graph, nodes = model.graph, []
    for tensor in list(graph.initializer):
        if tensor.data_type != TensorProto.FLOAT:
            continue
        w, name = numpy_helper.to_array(tensor), tensor.name
        if w.size < 64:
            continue
        if bits == 8 and w.ndim >= 2 and w.shape[0] > 1 and w.size / w.shape[0] >= 8:
            axes = tuple(range(1, w.ndim))
            scale = np.maximum(np.abs(w).max(axis=axes, keepdims=True), 1e-12) / 127
            tensor.CopyFrom(numpy_helper.from_array(np.round(w / scale).astype(np.int8), name + "_i8"))
            graph.initializer.append(numpy_helper.from_array(scale.astype(np.float32), name + "_s"))
            nodes += [helper.make_node("Cast", [name + "_i8"], [name + "_f"], to=TensorProto.FLOAT),
                      helper.make_node("Mul", [name + "_f", name + "_s"], [name])]
        elif np.isfinite(w.astype(np.float16)).all():
            tensor.CopyFrom(numpy_helper.from_array(w.astype(np.float16), name + "_f16"))
            nodes.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    for i, node in enumerate(nodes):
        graph.node.insert(i, node)


def save(model, src, dst):
    del model.graph.value_info[:]
    for output in model.graph.output:  # the declared detector shapes are wrong for most input sizes
        for i, dim in enumerate(output.type.tensor_type.shape.dim):
            dim.dim_param = f"{output.name}_{i}"
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"{os.path.basename(dst)}: {os.path.getsize(src) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.1f} MB")


class Crops(CalibrationDataReader):
    def __init__(self, path, name, count=128):
        crops = np.fromfile(path, np.uint8).reshape(-1, 112, 112, 3)[:count]
        self.items = iter([{name: ((c.transpose(2, 0, 1)[None] - 127.5) / 127.5).astype(np.float32)} for c in crops])

    def get_next(self):
        return next(self.items, None)


def main(out, calibration, recogniser, shortlister, detector, liveness):
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "tmp.onnx")
    path = lambda name: os.path.join(out, name + ".onnx")
    for name, src, bits in (("shortlister", shortlister, 8), ("detector", detector, 16), ("liveness", liveness, 16)):
        model = optimised(src, tmp)
        compact_weights(model, bits)
        save(model, src, path(name))

    model = optimised(recogniser, tmp)
    onnx.save(model, tmp)
    quantize_static(
        tmp, path("recogniser"), Crops(calibration, model.graph.input[0].name),
        quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Gemm"], per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )
    model = onnx.load(path("recogniser"))
    compact_weights(model, 8)  # the few layers left in floating point
    save(model, recogniser, path("recogniser"))
    os.remove(tmp)


main(*sys.argv[1:])
