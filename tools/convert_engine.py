# 为当前 Jetson 生成 TensorRT 推理引擎
# 通过本机 trtexec 将 --onnx 指定的模型编译为 FP16 引擎。已用同一 ONNX 构建引擎时可传 --plan。
# 从该 ONNX 读取 Ultralytics 模型元数据，封装引擎并保存到 weights/item_jetson.engine。
# 运行 python tools/convert_engine.py 后，视觉服务可通过 config/system_config.json 的 model.engine 加载此文件。

"""Build the bundled best.onnx as an Ultralytics engine on the current Jetson."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")


def save_engine(plan_path, output_path, onnx_path):
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    properties = {entry.key: entry.value for entry in model.metadata_props}
    missing = {"task", "stride", "imgsz", "names", "args", "end2end"} - properties.keys()
    if missing:
        raise ValueError(f"ONNX 缺少 Ultralytics 元数据 {', '.join(sorted(missing))}：{onnx_path}")
    if plan_path.stat().st_size == 0:
        raise ValueError(f"TensorRT plan 文件为空：{plan_path}")
    metadata = json.dumps(properties, ensure_ascii=False).encode("utf-8")
    prefix = len(metadata).to_bytes(4, "little")

    with TemporaryDirectory(dir=output_path.parent) as staging:
        staged_engine = Path(staging) / output_path.name
        with staged_engine.open("wb") as engine, plan_path.open("rb") as plan:
            engine.write(prefix)
            engine.write(metadata)
            shutil.copyfileobj(plan, engine)
        staged_engine.replace(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=WEIGHTS / "best.onnx",
                        help="Ultralytics ONNX used to build the engine")
    parser.add_argument("--plan", type=Path, help="Use a local trtexec plan already built from the specified ONNX")
    args = parser.parse_args()
    output = WEIGHTS / "item_jetson.engine"

    if args.plan is not None:
        save_engine(args.plan, output, args.onnx)
    else:
        with TemporaryDirectory() as staging:
            plan = Path(staging) / "item.plan"
            subprocess.run(
                [
                    str(TRTEXEC), f"--onnx={args.onnx}", f"--saveEngine={plan}",
                    "--fp16", "--memPoolSize=workspace:1024", "--buildOnly",
                ],
                check=True,
            )
            save_engine(plan, output, args.onnx)
    print(output)


if __name__ == "__main__":
    main()
