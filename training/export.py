#!/usr/bin/env python
"""Export the helmet detector to a TensorRT engine. Run ON THE JETSON: engines are
device- and TensorRT-version-specific.

  python training/export.py --weights best.pt                 FP16 engine, imgsz 640
  python training/export.py --weights best.pt --int8 --data data/yolo/dataset.yaml
      INT8, calibrated on real images (use your own camera's frames when you have them)
  python training/export.py --weights best.pt --onnx          ONNX only (for trtexec /
      the C++ runtime: trtexec --onnx=best.onnx --fp16 --saveEngine=helmet_fp16.engine)
Equivalent CLI: yolo export model=best.pt format=engine half=True imgsz=640
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--data", default="data/yolo/dataset.yaml")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--workspace", type=float, default=2.0, help="GiB")
    a = ap.parse_args()
    from ultralytics import YOLO

    m = YOLO(a.weights)
    if a.onnx:
        out = m.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False)
    elif a.int8:
        out = m.export(format="engine", imgsz=a.imgsz, int8=True, data=a.data,
                       workspace=a.workspace)
    else:
        out = m.export(format="engine", imgsz=a.imgsz, half=True, workspace=a.workspace)
    print(f"exported: {out}")


if __name__ == "__main__":
    main()
