// The first convolution is the only temporal operation. The ResNet trunk
// already treats the frame dimension as batch. Keep all weights unchanged.
import { createRequire } from "node:module";
const { onnx } = createRequire(import.meta.url)(
  "./node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js",
);
export function variableFrames(bytes) {
  const model = onnx.ModelProto.decode(bytes),
    g = model.graph;
  for (const port of [g.input[0], g.output[0]]) {
    const d = port.type.tensorType.shape.dim[2];
    if (Number(d.dimValue) !== 50) throw Error("Unexpected visual time axis");
    delete d.dimValue;
    d.dimParam = "frames";
  }
  const shapes = g.node.filter((n) => n.opType === "Reshape");
  if (shapes.length !== 2) throw Error("Unexpected visual graph");
  for (const [i, node] of shapes.entries()) {
    const raw = g.initializer.find((t) => t.name === node.input[1]).rawData;
    const shape = i === 0 ? [50, 64, 22, 22] : [1, 50, 512];
    if (
      raw.length !== 8 * shape.length ||
      shape.some((v, k) => Number(raw.readBigInt64LE(8 * k)) !== v)
    )
      throw Error("Unexpected frame reshape");
    raw.writeBigInt64LE(-1n, 8 * i);
  }
  return onnx.ModelProto.encode(model).finish();
}

// Conv3D with one input channel, five temporal taps and unit temporal stride
// is exactly a Conv2D over five adjacent frames arranged as channels.
export function spatialVisual(bytes) {
  const model = onnx.ModelProto.decode(variableFrames(bytes)),
    g = model.graph;
  const [conv, bn, prelu, pool, tr, reshape] = g.node;
  if (
    [conv, bn, prelu, pool, tr, reshape].map((n) => n.opType).join() !==
    "Conv,BatchNormalization,PRelu,MaxPool,Transpose,Reshape"
  )
    throw Error("Unexpected Falcon frontend");
  const weights = g.initializer.find((t) => t.name === conv.input[1]);
  const slope = g.initializer.find((t) => t.name === prelu.input[1]);
  if (weights.dims.join() !== "64,1,5,7,7" || slope.dims.join() !== "64,1,1,1")
    throw Error("Unexpected temporal kernel");
  weights.dims = [64, 5, 7, 7];
  slope.dims = [64, 1, 1];
  const dims = g.input[0].type.tensorType.shape;
  dims.dim = [dims.dim[2], { dimValue: 5 }, ...dims.dim.slice(3)];
  for (const node of [conv, pool])
    for (const a of node.attribute) {
      if (a.name === "pads")
        a.ints = [...a.ints.slice(1, 3), ...a.ints.slice(4)];
      if (a.name === "strides" || a.name === "kernel_shape")
        a.ints = a.ints.slice(1);
    }
  pool.output[0] = reshape.output[0];
  g.node.splice(4, 2);
  g.initializer = g.initializer.filter((t) => t.name !== reshape.input[1]);
  return onnx.ModelProto.encode(model).finish();
}
