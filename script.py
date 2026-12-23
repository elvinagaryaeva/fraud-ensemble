import onnxruntime as ort, numpy as np

rng = np.random.default_rng(0)
X29 = rng.random((3, 29)).astype(np.float32)

for f in ["meta_model.onnx", "lgb_model.onnx", "cat_model.onnx", "rf_model.onnx"]:
    s = ort.InferenceSession(f"models/{f}", providers=["CPUExecutionProvider"])
    print(f"\n=== {f} ===")
    print("  outputs:", [(o.name, o.shape, o.type) for o in s.get_outputs()])
    outs = s.run(None, {s.get_inputs()[0].name: X29})
    for i, o in enumerate(outs):
        if isinstance(o, np.ndarray):
            print(f"  output[{i}] ndarray shape={o.shape} dtype={o.dtype} value={o}")
        elif isinstance(o, list):
            print(f"  output[{i}] list len={len(o)} first={o[0] if o else None}")
        elif isinstance(o, dict):
            print(f"  output[{i}] dict keys={list(o.keys())}")
        else:
            print(f"  output[{i}] type={type(o)} value={o}")