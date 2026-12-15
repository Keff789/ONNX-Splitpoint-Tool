"""Remove Q/DQ in front of grouped Conv nodes (group>1): weights become fp32
initializers, the activation input is taken before its QuantizeLinear.
TRT 10.3 has no INT8 tactic for these grouped convs (RegNetX); they then run in FP16."""
import sys, numpy as np, onnx
from onnx import numpy_helper, helper
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
init = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
def const(name):
    if name in init: return numpy_helper.to_array(init[name])
    n = prod.get(name)
    if n is not None and n.op_type == "Constant":
        return numpy_helper.to_array(n.attribute[0].t)
    raise KeyError(name)
cnt = 0
for n in g.node:
    if n.op_type != "Conv": continue
    grp = next((a.i for a in n.attribute if a.name == "group"), 1)
    if grp <= 1: continue
    # activation
    dq = prod.get(n.input[0])
    if dq is not None and dq.op_type == "DequantizeLinear":
        q = prod.get(dq.input[0])
        if q is not None and q.op_type == "QuantizeLinear":
            n.input[0] = q.input[0]
    # weight
    dqw = prod.get(n.input[1])
    if dqw is not None and dqw.op_type == "DequantizeLinear":
        w = const(dqw.input[0]).astype(np.float32)
        s = const(dqw.input[1]).astype(np.float32)
        z = const(dqw.input[2]).astype(np.float32) if len(dqw.input) > 2 and dqw.input[2] else 0
        axis = next((a.i for a in dqw.attribute if a.name == "axis"), 1)
        if np.ndim(s) == 1:
            shp = [1] * w.ndim; shp[axis] = -1
            s = s.reshape(shp); z = np.reshape(z, shp) if np.ndim(z) == 1 else z
        wf = (w - z) * s
        name = n.input[1] + "_fp32"
        g.initializer.append(numpy_helper.from_array(wf, name))
        n.input[1] = name
    cnt += 1
# drop now-unused nodes
used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
changed = True
while changed:
    changed = False
    for n in list(g.node):
        if n.op_type in ("QuantizeLinear", "DequantizeLinear", "Constant") and not any(o in used for o in n.output):
            g.node.remove(n); changed = True
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
for i in list(g.initializer):
    if i.name not in used: g.initializer.remove(i)
onnx.checker.check_model(m)
onnx.save(m, dst)
print("grouped convs unquantized:", cnt)
