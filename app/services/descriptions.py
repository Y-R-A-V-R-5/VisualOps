"""Explanatory text only. Every number shown in the UI comes from the model card."""

COMPONENTS = [
    ("Backbone", "backbone", "Stacked convolution blocks that shrink the image step by step.",
     "Feature extraction", "Turns pixels into edges, textures, parts and then whole objects."),
    ("Neck", "neck", "Upsampling and concatenation paths between backbone levels.",
     "Feature fusion", "Combines fine detail (small objects) with wider context (large objects)."),
    ("Detection head", "head", "Separate branches predict box position and class score.",
     "Prediction", "Produces the final boxes and classes from the fused features."),
]
BLOCKS = {
    "Conv": "convolution, batch normalisation and activation; a stride of 2 halves resolution",
    "C3k2": "cross-stage partial block that extracts features with few parameters",
    "C2f": "cross-stage partial block that keeps intermediate features",
    "SPPF": "pools at several receptive fields to add context",
    "C2PSA": "attention over spatial positions",
    "A2C2f": "area-attention feature block",
    "Upsample": "doubles feature map resolution",
    "Concat": "joins feature maps from different levels",
    "Detect": "multi-scale detection layer",
}
METRICS = [
    ("precision", "Precision", "Correct detections ÷ all detections.",
     "How trustworthy a detection is.", "Higher means fewer false alarms."),
    ("recall", "Recall", "Real objects found ÷ all real objects.",
     "How much the model misses.", "Higher means fewer missed objects."),
    ("f1", "F1-score", "Harmonic mean of precision and recall.",
     "The balance between the two.", "High only when both are high."),
    ("mAP50", "mAP@50", "Mean average precision with a match at IoU ≥ 0.50.",
     "Ranking quality across classes with loose box matching.", "Higher is better."),
    ("mAP75", "mAP@75", "Mean average precision with a match at IoU ≥ 0.75.",
     "Quality when boxes must be tight.", "Higher means better placed boxes."),
    ("mAP50_95", "mAP@50-95", "Average of mAP at IoU thresholds 0.50 to 0.95.",
     "Detection and localisation together.", "Higher is better; usually well below mAP@50."),
    (None, "IoU", "Overlap area ÷ combined area of a predicted and a true box.",
     "How well one box fits. It decides matches for mAP; no average IoU is reported.",
     "1 is a perfect fit, 0 is no overlap."),
]
# (group, name, unit, what it controls, effect)
PARAMETERS = [
    ("Training", "epochs", "epochs", "Maximum passes over the training set.", "More can improve accuracy but costs time and may overfit."),
    ("Training", "patience", "epochs", "Early-stopping wait without improvement.", "Lower stops sooner."),
    ("Training", "imgsz", "px", "Size images are resized to.", "Larger helps small objects; needs more memory."),
    ("Training", "batch", "images", "Images per update step.", "Larger gives steadier gradients; needs more memory."),
    ("Hardware", "device", "", "Processor used (0 is the first GPU).", "A GPU is far faster than a CPU."),
    ("Hardware", "workers", "processes", "Parallel data loading processes.", "More loads faster; uses more memory."),
    ("Hardware", "seed", "", "Random number seed.", "Makes runs more repeatable."),
    ("Data augmentation", "hsv_h", "fraction", "Random hue shift.", "Tolerance to colour differences."),
    ("Data augmentation", "hsv_s", "fraction", "Random saturation change.", "Tolerance to faded or vivid images."),
    ("Data augmentation", "hsv_v", "fraction", "Random brightness change.", "Tolerance to lighting."),
    ("Data augmentation", "degrees", "°", "Maximum random rotation.", "Tolerance to tilted cameras."),
    ("Data augmentation", "translate", "fraction", "Random shift of the image.", "Helps with partly visible objects."),
    ("Data augmentation", "scale", "gain", "Random resize range.", "Tolerance to distance changes."),
    ("Data augmentation", "fliplr", "probability", "Horizontal mirroring.", "Adds left-right variety."),
    ("Data augmentation", "mosaic", "probability", "Combines four images into one.", "Adds context and small objects."),
    ("Data augmentation", "mixup", "probability", "Blends two images.", "Regularises; too much can hurt."),
    ("Data augmentation", "close_mosaic", "epochs", "Turns mosaic off for the last epochs.", "Lets the model finish on natural images."),
    ("Optimization", "optimizer", "", "Rule used to update weights.", "Affects speed and stability of learning."),
    ("Optimization", "lr0", "", "Initial learning rate.", "Too high is unstable; too low is slow."),
    ("Optimization", "momentum", "", "SGD momentum, or beta1 for Adam and AdamW.", "Smooths updates."),
    ("Optimization", "weight_decay", "", "Penalty on large weights.", "Reduces overfitting."),
    ("Optimization", "cos_lr", "", "Cosine learning-rate schedule.", "Lowers the rate smoothly."),
    ("Optimization", "freeze", "layers", "Leading layers not updated.", "Faster and less overfitting; less adaptation."),
    ("Performance and memory", "amp", "", "Mixed-precision arithmetic.", "Faster on GPU with less memory."),
    ("Performance and memory", "cache", "", "Keeps decoded images on disk or in RAM.", "Faster epochs; uses storage."),
]
PLOT_TITLES = {
    "BoxF1_curve": "F1 Curve", "BoxP_curve": "Precision Curve", "BoxR_curve": "Recall Curve",
    "BoxPR_curve": "Precision-Recall Curve", "F1_curve": "F1 Curve", "P_curve": "Precision Curve",
    "R_curve": "Recall Curve", "PR_curve": "Precision-Recall Curve",
    "confusion_matrix": "Confusion Matrix",
    "confusion_matrix_normalized": "Normalized Confusion Matrix", "results": "Training Overview",
}
# (key, label, higher is better)
COMPARE = [
    ("test_precision", "Precision", True), ("test_recall", "Recall", True),
    ("test_f1", "F1", True), ("test_mAP50", "mAP@50", True),
    ("test_mAP50_95", "mAP@50-95", True), ("val_mAP50_95", "Val mAP@50-95", True),
    ("overfit_gap", "Overfit gap", False), ("latency_ms", "Latency ms", False),
    ("fps", "FPS", True), ("size_MB", "Size MB", False), ("params_M", "Params M", False),
    ("GFLOPs", "GFLOPs", False),
]
