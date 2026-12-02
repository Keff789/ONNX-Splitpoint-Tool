"""Original artifact-reuse Conv fixture, independent of its synthetic SDK harness."""

INPUT_SHAPE = (1, 3, 8, 8)


def make_identity_conv_model():
    import numpy as np
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info('images', TensorProto.FLOAT, INPUT_SHAPE)
    out = helper.make_tensor_value_info('outputs', TensorProto.FLOAT, INPUT_SHAPE)
    weights = helper.make_tensor('weights', TensorProto.FLOAT, [3, 3, 1, 1], np.eye(3, dtype=np.float32).ravel())
    graph = helper.make_graph([helper.make_node('Conv', ['images', 'weights'], ['outputs'])], 'fixture', [inp], [out], [weights])
    # Keep the original test's default ModelProto metadata. Compiler callers
    # may normalize IR/opset compatibility without changing this graph.
    return helper.make_model(graph)
