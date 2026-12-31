"""Development only. Pre-optimise the ONNX models and store weights as float16.

    python tools/shrink-models.py <out dir> <name>=<model.onnx> ...

Weights are cast back to float32 when the session loads, so all arithmetic is
still done in float32; only the file gets smaller.
Needs: pip install onnx onnxruntime numpy
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def shrink(src, dst):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = dst
    options.log_severity_level = 3
    ort.InferenceSession(src, options, providers=["CPUExecutionProvider"])

    model = onnx.load(dst)
    graph = model.graph
    casts = []
    for tensor in graph.initializer:
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        half = values.astype(np.float16)
        if values.size < 64 or not np.isfinite(half).all():
            continue
        name = tensor.name
        tensor.CopyFrom(numpy_helper.from_array(half, name + "_f16"))
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    for i, node in enumerate(casts):
        graph.node.insert(i, node)
    del graph.value_info[:]
    for output in graph.output:  # the declared detector shapes are wrong for most input sizes
        for i, dim in enumerate(output.type.tensor_type.shape.dim):
            dim.dim_param = f"{output.name}_{i}"
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"{os.path.basename(dst)}: {os.path.getsize(src) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.1f} MB")


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    shrink(path, os.path.join(out, name + ".onnx"))
