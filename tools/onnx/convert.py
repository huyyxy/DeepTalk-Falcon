"""Build static Falcon Small ONNX graphs directly from the pinned tensor archive.
Inference architecture adapted from JusperLee/Falcon a591f63 (Apache-2.0).
"""

import json

import numpy as np
import onnx
from checkpoint import REVISION, SHA, WEIGHTS, digest, load
from onnx import helper as h
from onnx import numpy_helper as nh


class Graph:
    def __init__(self, state, prefix):
        self.w = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
        self.used = set()
        self.nodes = []
        self.data = {}

    def weight(self, k):
        self.used.add(k)
        return self.w[k]

    def const(self, a):
        a = np.asarray(a)
        if a.dtype == np.float64:
            a = a.astype("f")
        key = (a.shape, a.dtype.str, digest(a.tobytes()))
        if key not in self.data:
            self.data[key] = nh.from_array(a, "c" + str(len(self.data)))
        return self.data[key].name

    def op(self, kind, *xs, **kw):
        y = "v" + str(len(self.nodes))
        self.nodes.append(
            h.make_node(
                kind,
                [x if isinstance(x, str) else self.const(x) for x in xs],
                [y],
                name=y,
                **kw,
            )
        )
        return y

    def tr(self, x, *perm):
        return self.op("Transpose", x, perm=perm)

    def view(self, x, *shape):
        return self.op("Reshape", x, shape)

    def add(self, a, b):
        return self.op("Add", a, b)

    def mul(self, a, b):
        return self.op("Mul", a, b)

    def conv(self, x, p, groups=1, stride=1, pads=None, trans=False):
        w = self.weight(p + ".weight")
        n = w.ndim - 2
        b = [self.weight(p + ".bias")] if p + ".bias" in self.w else []
        return self.op(
            "ConvTranspose" if trans else "Conv",
            x,
            w,
            *b,
            group=groups,
            strides=[stride] * n if isinstance(stride, int) else stride,
            pads=pads if pads is not None else [i // 2 for i in w.shape[2:]] * 2,
        )

    def bn(self, x, p):
        return self.op(
            "BatchNormalization",
            x,
            *[
                self.weight(p + "." + k)
                for k in ("weight", "bias", "running_mean", "running_var")
            ],
            epsilon=1e-5,
        )

    def prelu(self, x, p, n=2):
        return self.op("PRelu", x, self.weight(p + ".weight").reshape(-1, *([1] * n)))

    def visual(self):
        x = self.conv("mouth", "frontend3D.0", stride=[1, 2, 2], pads=[2, 3, 3] * 2)
        x = self.prelu(self.bn(x, "frontend3D.1"), "frontend3D.2", 3)
        x = self.op(
            "MaxPool", x, kernel_shape=[1, 3, 3], strides=[1, 2, 2], pads=[0, 1, 1] * 2
        )
        x = self.view(self.tr(x, 0, 2, 1, 3, 4), 50, 64, 22, 22)
        for i in range(1, 5):
            for j in range(2):
                p = f"trunk.layer{i}.{j}."
                s = 2 if i > 1 and j == 0 else 1
                r = (
                    x
                    if s == 1
                    else self.bn(
                        self.conv(x, p + "downsample.0", stride=s), p + "downsample.1"
                    )
                )
                x = self.prelu(
                    self.bn(self.conv(x, p + "conv1", stride=s), p + "bn1"), p + "relu1"
                )
                x = self.prelu(
                    self.add(self.bn(self.conv(x, p + "conv2"), p + "bn2"), r),
                    p + "relu2",
                )
        return self.tr(self.view(self.op("GlobalAveragePool", x), 1, 50, 512), 0, 2, 1)

    def norm(self, x, p, axes, eps=1e-5):
        def mean(a):
            # Avoid a single very long FP32 accumulation in WASM GroupNorm.
            for axis in reversed(axes):
                a = self.op("ReduceMean", a, axes=[axis], keepdims=1)
            return a

        d = self.op("Sub", x, mean(x))
        y = self.op("Div", d, self.op("Sqrt", self.add(mean(self.mul(d, d)), eps)))
        g, b = ("gamma", "beta") if p + ".gamma" in self.w else ("weight", "bias")
        return self.add(
            self.mul(
                y,
                self.weight(p + "." + g).reshape(1, -1, 1, 1)
                if g == "weight"
                else self.weight(p + "." + g),
            ),
            self.weight(p + "." + b).reshape(1, -1, 1, 1)
            if g == "weight"
            else self.weight(p + "." + b),
        )

    def hw(self, x, p, t):
        # GroupNorm(1,C) reduces all non-batch axes. Running moments then
        # accumulate channels and time independently at each frequency.
        x = self.norm(x, p + ".global_layer_norm.norm", [1, 2, 3], 1e-8)
        gain = self.weight(p + ".cumulate_ln.gain")
        count = np.arange(1, t + 1, dtype="f")[None, None, :, None] * gain.shape[1]

        def total(y):
            return self.op(
                "CumSum", self.op("ReduceSum", y, [1], keepdims=1), np.int64(2)
            )

        s = total(x)
        mu = self.op("Div", s, count)
        var = self.add(
            self.op(
                "Div",
                self.op("Sub", total(self.mul(x, x)), self.mul(self.mul(mu, 2.0), s)),
                count,
            ),
            self.mul(mu, mu),
        )
        y = self.op("Div", self.op("Sub", x, mu), self.op("Sqrt", self.add(var, 1e-8)))
        return self.add(self.mul(y, gain), self.weight(p + ".cumulate_ln.bias"))

    def lstm(self, x, p, hid, bi=False):
        # Reorder each direction's IFGO tensors to ONNX IOFC.
        def gates(k):
            rows = []
            for suffix in ["", "_reverse"] if bi else [""]:
                a = self.weight(p + "." + k + "_l0" + suffix)
                rows.append(a.reshape(4, hid, -1)[[0, 3, 1, 2]].reshape(a.shape))
            return np.stack(rows)

        b = np.concatenate([gates("bias_ih"), gates("bias_hh")], 1)
        y = self.op(
            "LSTM",
            x,
            gates("weight_ih"),
            gates("weight_hh"),
            b,
            hidden_size=hid,
            direction="bidirectional" if bi else "forward",
        )
        return self.view(self.tr(y, 0, 2, 1, 3), 0, 0, -1)

    def video(self):
        p = "separator.video_net."
        r = self.prelu(
            self.conv("visual", p + "gateway.conv", 512), p + "gateway.act", 1
        )
        x = self.prelu(
            self.bn(self.conv(r, p + "projection.conv"), p + "projection.norm"),
            p + "projection.act",
            1,
        )
        x = self.tr(self.lstm(self.tr(x, 2, 0, 1), p + "rnn", 32), 1, 2, 0)
        x = self.conv(
            self.add(r, self.conv(x, p + "residual_conv.conv")),
            "separator.caf.v_proj",
            16,
        )
        return self.view(
            self.op("Gather", x, np.arange(251) * 50 // 251, axis=2), 1, 112, 251, 1
        )

    def refine(self, x, i, t, f):
        base = "separator.audio_net.process_"
        for axis, bi, hid in [("f", True, 24), ("t", False, 72)]:
            p = base + axis + "_layers." + str(i)
            y = self.norm(x, p + ".norm", [1])
            y = self.tr(self.view(y, 64, t, f), *((2, 1, 0) if bi else (1, 2, 0)))
            y = self.lstm(y, p + ".rnn", hid, bi)
            y = self.op("MatMul", y, self.weight(p + ".out_proj.weight").T)
            x = self.add(
                x, self.view(self.tr(y, *((2, 1, 0) if bi else (2, 0, 1))), 1, 64, t, f)
            )
        p = base + "att_layers." + str(i) + "."

        def proj(a, name):
            k = p + name
            return self.norm(
                self.prelu(self.conv(a, k + ".conv"), k + ".act"), k + ".norm", [1, 3]
            )

        def heads(name):
            a = self.op(
                "Concat", *[proj(x, name + "." + str(j)) for j in range(4)], axis=0
            )
            return self.view(self.tr(a, 0, 2, 1, 3), 4, t, -1)

        q, k, v = map(heads, ["Queries", "Keys", "Values"])
        score = self.op(
            "Div", self.op("MatMul", q, self.tr(k, 0, 2, 1)), float((4 * f) ** 0.5)
        )
        score = self.add(score, np.triu(np.full((t, t), -np.inf, "f"), 1))
        y = self.op("MatMul", self.op("Softmax", score, axis=-1), v)
        y = self.view(self.tr(self.view(y, 4, t, 16, f), 0, 2, 1, 3), 1, 64, t, f)
        return self.add(x, proj(y, "attn_concat_proj"))

    def inject(self, x, g, p, t, f, gt):
        def block(a, name, n):
            return self.hw(self.conv(a, p + name + ".conv", 64), p + name + ".norm", n)

        def up(a):
            if t == gt:
                return a
            return self.op(
                "Resize",
                a,
                "",
                "",
                [1, 64, t, f],
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            )

        return self.add(
            self.mul(
                block(x, "local_embedding", t),
                up(self.op("Sigmoid", block(g, "global_gate", gt))),
            ),
            up(block(g, "global_embedding", gt)),
        )

    def audio(self, x):
        p = "separator.audio_net."
        r = self.prelu(self.conv(x, p + "gateway.conv", 112), p + "gateway.act")
        x = self.prelu(
            self.hw(self.conv(r, p + "projection.conv"), p + "projection.norm", 251),
            p + "projection.act",
        )
        sizes = [(251, 129), (126, 65), (63, 33), (32, 17)]
        down = []
        for i, (t, f) in enumerate(sizes):
            k = p + f"downsample_layers.{i}."
            x = self.hw(self.conv(x, k + "conv", 64, 2 if i else 1), k + "norm", t)
            if i == 3:
                x = self.refine(x, i, t, f)
            down.append(x)
        fused = [
            self.inject(down[i], down[3], p + f"fusion_layers.{i}.", t, f, 32)
            for i, (t, f) in enumerate(sizes)
        ]
        x = fused[-1]
        # The upstream decoder uses concat indices 3,1,0 (index 2 is dormant).
        for i, j in [(2, 3), (1, 1), (0, 0)]:
            t, f = sizes[i]
            x = self.inject(
                fused[i], x, p + f"concat_layers.{j}.", t, f, sizes[i + 1][0]
            )
            x = self.refine(self.add(x, down[i]), i, t, f)
        return self.add(self.conv(x, p + "residual_conv.conv"), r)

    def separator(self):
        emb = self.conv("spectrum", "encoder.conv.conv", pads=[2, 1, 0, 1])
        a = self.conv(
            self.op("Relu", self.hw(emb, "audio_bottleneck.pre_norm", 251)),
            "audio_bottleneck.conv",
        )
        x = self.audio(self.add(self.add(self.audio(a), self.video()), a))
        p = "mask_generator.mask_generator."
        mask = self.op("Relu", self.conv(self.prelu(x, p + "0"), p + "1.conv"))

        def halves(a):
            return [self.op("Slice", a, [j], [j + 56], [1]) for j in (0, 56)]

        mr, mi = halves(mask)
        er, ei = halves(emb)
        real = self.op("Sub", self.mul(er, mr), self.mul(ei, mi))
        imag = self.add(self.mul(er, mi), self.mul(ei, mr))
        x = self.op("Concat", real, imag, axis=1)
        x = self.op("Pad", x, [0, 0, 2, 0, 0, 0, 0, 0])
        return self.op(
            "Slice", self.conv(x, "decoder.decoder", trans=True), [0], [-1], [2]
        )

    def save(self, name, inputs, y, output, shape):
        unused = sorted(set(self.w) - self.used)
        for k in unused:
            if not (
                k.endswith(".num_batches_tracked")
                or k.startswith(
                    ("spk_pool_proj.", "separator.audio_net.concat_layers.2.")
                )
            ):
                raise ValueError(k)
        self.nodes.append(h.make_node("Identity", [y], [output]))

        def info(n, s):
            return h.make_tensor_value_info(n, onnx.TensorProto.FLOAT, s)

        g = h.make_graph(
            self.nodes,
            name,
            [info(k, v) for k, v in inputs.items()],
            [info(output, shape)],
            list(self.data.values()),
        )
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(m, full_check=True)
        path = WEIGHTS / f"falcon_{name}.onnx"
        path.write_bytes(m.SerializeToString())
        return {
            "file": path.name,
            "sha256": digest(path.read_bytes()),
            "inputs": inputs,
            "outputs": {output: shape},
            "used": len(self.used),
            "excluded": unused,
        }


if __name__ == "__main__":
    d = load()
    v = Graph(d, "video_model.")
    a = Graph(d, "audio_model.")
    if len(a.w) + len(v.w) != len(d):
        raise ValueError("Unknown state dictionary prefix")
    models = [
        v.save(
            "visual", {"mouth": [1, 1, 50, 88, 88]}, v.visual(), "visual", [1, 512, 50]
        ),
        a.save(
            "separator",
            {"spectrum": [1, 3, 251, 129], "visual": [1, 512, 50]},
            a.separator(),
            "target",
            [1, 2, 252, 129],
        ),
    ]
    manifest = {
        "source": "JusperLee/Falcon",
        "revision": REVISION,
        "checkpoint_sha256": SHA,
        "opset": 17,
        "dtype": "float32",
        "models": models,
        "sample_rate": 16000,
        "window_samples": 32000,
        "fps": 25,
        "mouth_mean": 0.421,
        "mouth_std": 0.165,
        "fft": 256,
        "hop": 128,
        "face": {
            "file": "Pikachu",
            "sha256": "5037ba1f49905b783a1c973d5d58b834a645922cc2814c8e3ca630a38dc24431",
        },
    }
    (WEIGHTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
