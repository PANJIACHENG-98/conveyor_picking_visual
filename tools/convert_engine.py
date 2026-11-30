"""Build the bundled best.onnx as an Ultralytics engine on the current Jetson."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")


def save_engine(plan_path, output_path):
    # item.engine and best.onnx were exported together with the same model metadata.
    with (WEIGHTS / "item.engine").open("rb") as reference:
        prefix = reference.read(4)
        metadata = reference.read(int.from_bytes(prefix, "little"))

    with TemporaryDirectory(dir=output_path.parent) as staging:
        staged_engine = Path(staging) / output_path.name
        with staged_engine.open("wb") as engine, plan_path.open("rb") as plan:
            engine.write(prefix)
            engine.write(metadata)
            shutil.copyfileobj(plan, engine)
        staged_engine.replace(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, help="Use a local trtexec plan already built from best.onnx")
    args = parser.parse_args()
    output = WEIGHTS / "item_jetson.engine"

    if args.plan is not None:
        save_engine(args.plan, output)
    else:
        with TemporaryDirectory() as staging:
            plan = Path(staging) / "item.plan"
            subprocess.run(
                [
                    str(TRTEXEC), f"--onnx={WEIGHTS / 'best.onnx'}", f"--saveEngine={plan}",
                    "--fp16", "--workspace=1024", "--buildOnly",
                ],
                check=True,
            )
            save_engine(plan, output)
    print(output)


if __name__ == "__main__":
    main()
