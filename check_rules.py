#!/usr/bin/env python3
"""check_rules.py - fails (exit 1) if the repo breaks THE RULE: no pretrained model / weights / DNN of any kind.

Scans every *.py (AST, not regex):  banned imports, banned cv2 APIs (dnn, cascades, HOG people detector, ...),
network-capable imports (offline rule), pickle/joblib loads, string literals naming model files.
Also scans: requirements.txt / config files for banned packages or model-file names, and the file tree for
model files (.pt .pth .onnx .pb .weights .caffemodel .tflite .h5 .ckpt .safetensors .pkl .joblib, cascade .xml).

  python check_rules.py            # scan this repo
  python check_rules.py --selftest # prove the checker really fails on violations (writes to a temp dir)
"""
import argparse, ast, os, re, sys, tempfile

BANNED_MODULES = {
    # frameworks / model zoos
    "torch", "torchvision", "torchaudio", "ultralytics", "transformers", "onnx", "onnxruntime", "tensorflow", "keras",
    "tflite_runtime", "openvino", "tensorrt", "coremltools", "mmdet", "mmcv", "mmengine", "detectron2", "timm", "effdet",
    "clip", "open_clip", "segment_anything", "groundingdino", "yolov5", "paddle", "paddlepaddle", "mxnet", "caffe",
    "jax", "flax", "huggingface_hub", "diffusers", "dlib", "face_recognition", "mediapipe", "easyocr", "pytesseract",
    # network access (offline rule)
    "requests", "httpx", "aiohttp", "urllib3", "socket", "http", "ftplib", "gdown", "wget",
}
BANNED_DOTTED = {"urllib.request", "urllib.urlopen", "http.client", "pickle", "joblib", "dill", "cloudpickle"}
BANNED_CV2_ATTRS = {"dnn", "readNet", "readNetFromONNX", "readNetFromCaffe", "readNetFromTensorflow", "readNetFromDarknet",
                    "readNetFromTorch", "dnn_DetectionModel", "dnn_Net", "CascadeClassifier", "HOGDescriptor",
                    "HOGDescriptor_getDefaultPeopleDetector", "getDefaultPeopleDetector", "FaceDetectorYN",
                    "FaceRecognizerSF", "TextDetectionModel", "ximgproc_createStructuredEdgeDetection",
                    "createStructuredEdgeDetection"}
MODEL_EXT = (".pt", ".pth", ".onnx", ".pb", ".weights", ".caffemodel", ".prototxt", ".tflite", ".h5", ".hdf5", ".ckpt",
             ".safetensors", ".pkl", ".pickle", ".joblib", ".mlmodel", ".engine", ".trt")
CASCADE_XML = re.compile(r"(haarcascade|lbpcascade|cascade)", re.I)
SKIP_DIRS = {".git", "__pycache__", "data", "examples", "results", "results_dev", "outs", "venv", ".venv", "node_modules"}


def scan_py(path, selfscan):
    bad = []
    try:
        tree = ast.parse(open(path, encoding="utf-8").read(), path)
    except SyntaxError as e:
        return ["%s: cannot parse (%s)" % (path, e)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top, full = a.name.split(".")[0], a.name
                if top in BANNED_MODULES or full in BANNED_DOTTED or top in BANNED_DOTTED:
                    bad.append("%s:%d banned import '%s'" % (path, node.lineno, full))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top, full = node.module.split(".")[0], node.module
            if top in BANNED_MODULES or full in BANNED_DOTTED or top in BANNED_DOTTED:
                bad.append("%s:%d banned import 'from %s'" % (path, node.lineno, full))
            if top == "cv2" and any(a.name in BANNED_CV2_ATTRS for a in node.names):
                bad.append("%s:%d banned cv2 API import" % (path, node.lineno))
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "cv2" and node.attr in BANNED_CV2_ATTRS:
                bad.append("%s:%d banned cv2 API 'cv2.%s'" % (path, node.lineno, node.attr))
            if node.attr in ("load_state_dict", "from_pretrained", "load_weights", "readNetFromONNX", "getDefaultPeopleDetector"):
                bad.append("%s:%d model-loading call '.%s'" % (path, node.lineno, node.attr))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("pickle", "joblib", "torch", "dill"):
                bad.append("%s:%d '%s.load' call" % (path, node.lineno, node.func.value.id))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and not selfscan:
            v = node.value.strip().lower()
            if len(v) < 200 and v.endswith(MODEL_EXT + (".xml",)) and " " not in v:
                bad.append("%s:%d string names a model/cascade file: '%s'" % (path, node.lineno, node.value))
    return bad


def scan_text(path):
    bad = []
    txt = open(path, encoding="utf-8", errors="ignore").read().lower()
    for i, line in enumerate(txt.splitlines(), 1):
        code = line.split("#")[0]
        name = re.split(r"[=<>~! \[;]", code.strip())[0] if path.endswith("requirements.txt") else ""
        if name and name.replace("-", "_") in BANNED_MODULES:
            bad.append("%s:%d banned package '%s'" % (path, i, name))
        if not path.endswith("requirements.txt"):
            for ext in MODEL_EXT + (".xml",):
                if re.search(re.escape(ext) + r"(\W|$)", code):
                    bad.append("%s:%d references model file extension '%s'" % (path, i, ext))
    return bad


def scan_tree(root):
    bad, nfiles = [], 0
    me = os.path.abspath(__file__)
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for fn in fns:
            p = os.path.join(dp, fn)
            low = fn.lower()
            nfiles += 1
            if low.endswith(MODEL_EXT + (".xml",)):
                bad.append("%s: model / cascade file present in repo" % p)
            elif low.endswith(".py"):
                bad += scan_py(p, os.path.abspath(p) == me)
            elif low.endswith((".yaml", ".yml", ".txt", ".cfg", ".toml", ".json")) and fn != "gt.json":
                bad += scan_text(p)
    return bad, nfiles


def selftest():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "a.py"), "w").write("import torch\nimport cv2\nn = cv2.dnn.readNet('x')\nc = cv2.CascadeClassifier('h.xml')\n")
        open(os.path.join(d, "b.py"), "w").write("from ultralytics import YOLO\nm = YOLO('yolov8n.pt')\n")
        open(os.path.join(d, "w.onnx"), "w").write("x")
        open(os.path.join(d, "requirements.txt"), "w").write("numpy==1\ntorchvision==0.1\n")
        bad, _ = scan_tree(d)
        print("self-test: planted 6 violations, checker reported %d:" % len(bad))
        for b in bad:
            print("  FAIL", os.path.relpath(b, d) if b.startswith(d) else b.replace(d + os.sep, ""))
        return len(bad) >= 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        ok = selftest()
        print("SELF-TEST", "PASSED (checker catches violations)" if ok else "FAILED (checker is blind)")
        sys.exit(0 if ok else 1)
    bad, n = scan_tree(a.root)
    print("check_rules: scanned %d files under %s" % (n, a.root))
    if bad:
        for b in bad:
            print("  VIOLATION", b)
        print("RESULT: FAIL (%d violations)" % len(bad))
        sys.exit(1)
    print("RESULT: PASS - no banned imports, no model files, no cv2.dnn / cascades / HOG detector, no network imports")


if __name__ == "__main__":
    main()
