"""Losslessly share ONNX data across fresh and hold. No weight/activation casts."""
from pathlib import Path

from . import distill

FILE = "weights.bin"


def share(directory: Path, graphs):
    """Keep small shape constants inline for shape inference and target runtimes."""
    import onnx

    offsets = {}
    target = directory / FILE
    with target.open("xb") as data:
        for name, info in graphs.items():
            path = directory / (name + ".onnx")
            model = onnx.load(path)
            g = model.graph
            # Six attention layers use the same sinusoidal table. Lift large
            # tensor constants into initializers so that storage is shared.
            for i in reversed(range(len(g.node))):
                node = g.node[i]
                if (node.op_type == "Constant" and len(node.attribute) == 1
                        and node.attribute[0].name == "value"
                        and len(node.attribute[0].t.raw_data) >= 4096):
                    tensor = g.initializer.add()
                    tensor.CopyFrom(node.attribute[0].t)
                    tensor.name = node.output[0]
                    del g.node[i]
            for t in g.initializer:
                payload = t.raw_data
                if len(payload) < 4096:
                    continue
                # Exact byte equality. Each tensor retains its own dtype and shape.
                if payload not in offsets:
                    offsets[payload] = data.tell()
                    data.write(payload)
                onnx.external_data_helper.set_external_data(
                    t, location=FILE, offset=offsets[payload], length=len(payload))
                t.ClearField("raw_data")
            path.write_bytes(model.SerializeToString())
            info.update(bytes=path.stat().st_size, sha256=distill.digest(path))
    for name in graphs:
        onnx.checker.check_model(str(directory / (name + ".onnx")), full_check=True)
    return dict(file=FILE, bytes=target.stat().st_size, sha256=distill.digest(target))
