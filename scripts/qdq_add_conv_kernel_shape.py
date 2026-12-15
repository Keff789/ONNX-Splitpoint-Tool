"""TensorRT 10.3 needs Conv.kernel_shape when the weights come from DequantizeLinear (else checkSpatialDims fails).
Adds kernel_shape = weight dims[2:] to every Conv lacking it; numerics unchanged."""
import sys
import onnx
from onnx import helper
for path in sys.argv[1:]:
    m = onnx.load(path)
    init = {t.name: t for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    n_fix = 0
    for n in m.graph.node:
        if n.op_type != "Conv" or any(a.name == "kernel_shape" for a in n.attribute):
            continue
        w = n.input[1]
        src = prod[w].input[0] if w in prod and prod[w].op_type == "DequantizeLinear" else w
        if src in init:
            n.attribute.append(helper.make_attribute("kernel_shape", list(init[src].dims)[2:]))
            n_fix += 1
    onnx.save(m, path)
    print(path, "kernel_shape added:", n_fix)
