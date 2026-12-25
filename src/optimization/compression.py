"""Static INT8 quantisation of the champion (ONNX), reported next to FP32."""
import shutil

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from src.data.dataset import split_images
from src.evaluation.metrics import OUT, efficiency, scores, validate


class Calibration(CalibrationDataReader):
    def __init__(self, input_name, imgsz, count):
        box = LetterBox(new_shape=(imgsz, imgsz), auto=False)
        self.data = ({input_name: self.tensor(box(image=cv2.imread(p)))}
                     for p in split_images("train")[:count])

    @staticmethod
    def tensor(img):
        return img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    def get_next(self):
        return next(self.data, None)


def compress(weights, imgsz, settings, images):
    source = OUT / "champion.pt"
    shutil.copy2(weights, source)
    head = f"/model.{len(YOLO(str(source)).model.model) - 1}/"
    fp32 = YOLO(str(source)).export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False,
                                    device="cpu")
    int8 = source.with_name("champion_int8.onnx")
    graph = onnx.load(fp32)
    # The detection head stays FP32: quantising it hurts accuracy badly.
    quantize_static(fp32, str(int8),
                    Calibration(graph.graph.input[0].name, imgsz, settings["calibration_images"]),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=[n.name for n in graph.graph.node if head in n.name])
    small = onnx.load(int8)
    del small.metadata_props[:]
    small.metadata_props.extend(graph.metadata_props)  # class names, stride
    onnx.save(small, int8)

    rows = []
    for label, path in (("onnx_fp32", source.with_suffix(".onnx")), ("onnx_int8", int8)):
        box = validate(YOLO(str(path), task="detect"), "test", label, imgsz,
                       device="cpu", batch=1)
        rows.append({"model": label, **scores(box, "test"),
                     **efficiency(path, imgsz, images, on="cpu")})
    return rows
