"""Offline RK3576 compile probe for verified Toy ONNX bundles.

Run with a separate RKNN-Toolkit2 environment. Compilation is not a hardware
validation. --blocks explicitly builds *only* the depth and motor benchmarks.
They omit the Transformer, memory, risk and the conversion to joint targets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def _checked(path, spec):
    data = path.read_bytes()
    if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path.name}")
    return data


def _load(root, meta):
    import onnx

    if (meta["format"] != "t1_joint_onnx_v1" or meta["dt_s"] != .02
            or meta["outputs"] != ["target_rad", "next_memory", "next_phase", "mean"]
            or meta.get("verification", {}).get("ticks", 0) < 25):
        raise ValueError("Expected a verified 50 Hz T1 ONNX bundle")
    weights = b""
    if "weights" in meta:
        if meta["weights"]["file"] != "weights.bin":
            raise ValueError("Unexpected external weight location")
        weights = _checked(root / "weights.bin", meta["weights"])
    graphs = {}
    for key in ("fresh", "hold"):
        spec = meta["graphs"][key]
        model = onnx.load_from_string(_checked(root / f"{key}.onnx", spec))
        if ([v.name for v in model.graph.input] != spec["inputs"]
                or [v.name for v in model.graph.output] != meta["outputs"]):
            raise ValueError(f"Unexpected I/O for {key}")
        # Materialize only the exact shared byte ranges emitted by onnx_storage.
        for t in model.graph.initializer:
            if t.data_location != onnx.TensorProto.EXTERNAL:
                continue
            fields = {item.key: item.value for item in t.external_data}
            start, size = int(fields["offset"]), int(fields["length"])
            if (fields["location"] != "weights.bin" or start < 0 or size <= 0
                    or start + size > len(weights)):
                raise ValueError(f"Invalid external tensor {t.name}")
            t.raw_data = weights[start:start + size]
            t.ClearField("external_data")
            t.data_location = onnx.TensorProto.DEFAULT
        onnx.checker.check_model(model)
        graphs[key] = model
    return graphs


def _blocks(graphs):
    """Extract two independent microbenchmarks at exact ONNX tensor boundaries."""
    import onnx

    fresh, hold = graphs["fresh"], graphs["hold"]
    depth = onnx.utils.Extractor(fresh).extract_model(
        ["depth_m"], ["/actor_obs_camera_depth/Reshape_1_output_0"])
    inputs = []
    widths = []
    weights = {v.name: v for v in hold.graph.initializer}
    for name in ("fast", "scene"):
        weight = f"net.spatial_actor.motion.{name}.0.weight"
        hits = [n for n in hold.graph.node if n.op_type == "Gemm" and n.input[1] == weight]
        if len(hits) != 1 or not any(a.name == "transB" and a.i == 1 for a in hits[0].attribute):
            raise ValueError(f"Cannot identify {name} boundary")
        inputs.append(hits[0].input[0])
        widths.append(weights[weight].dims[1])
    actor = onnx.utils.Extractor(hold).extract_model(inputs, ["mean"])
    # Shape inference loses the scene width through the dynamic history gather.
    for v, width in zip(actor.graph.input, widths, strict=True):
        v.CopyFrom(onnx.helper.make_tensor_value_info(v.name, onnx.TensorProto.FLOAT, [1, width]))
    return {"depth_encoder": depth, "actor_mean": actor}


def _compile(source, target):
    from rknn.api import RKNN

    api = RKNN(verbose=False)
    try:
        for step, kwargs in (
            ("config", dict(target_platform="rk3576", optimization_level=1, float_dtype="float16")),
            ("load_onnx", dict(model=str(source))),
            ("build", dict(do_quantization=False)),
            ("export_rknn", dict(export_path=str(target))),
        ):
            if getattr(api, step)(**kwargs) != 0:
                raise RuntimeError(f"RK3576 {step} failed for {source.name}")
    finally:
        api.release()
    if not target.is_file() or not target.stat().st_size:
        raise RuntimeError(f"No model produced for {source.name}")


def _signature(values):
    return [{"name": v.name, "shape": [d.dim_value for d in v.type.tensor_type.shape.dim]}
            for v in values]


def export(root, out, *, blocks=False):
    import onnx

    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {out}")
    meta = json.loads((root / "manifest.json").read_text())
    graphs = _load(root, meta)
    if blocks:
        graphs = _blocks(graphs)
    result = dict(format="toy_rk3576_compile_probe_v1", target="rk3576", float_dtype="float16",
                  scope="isolated_benchmarks" if blocks else "full_graphs", hardware_verified=False,
                  source_sha256=meta["source_sha256"], source_iteration=meta["source_iteration"],
                  profile=meta["profile"], graphs={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        stage = work / "output"
        stage.mkdir()
        for name, model in graphs.items():
            onnx.checker.check_model(model)
            source, target = work / f"{name}.onnx", stage / f"{name}.rknn"
            onnx.save(model, source)
            _compile(source, target)
            data = target.read_bytes()
            result["graphs"][name] = dict(onnx_inputs=_signature(model.graph.input),
                                          onnx_outputs=_signature(model.graph.output),
                                          bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        (stage / "compile.json").write_text(json.dumps(result, indent=2) + "\n")
        if sum(p.stat().st_size for p in stage.iterdir()) > 15_000_000:
            raise ValueError("RK3576 output exceeds the 15 MB budget")
        stage.rename(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", action="store_true",
                        help="Benchmark only the depth encoder and raw action mean. Incomplete policy.")
    args = parser.parse_args()
    print(json.dumps(export(args.bundle, args.out, blocks=args.blocks), indent=2))
