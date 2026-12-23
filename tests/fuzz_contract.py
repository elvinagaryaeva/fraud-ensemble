#!/usr/bin/env python3
"""Fuzzing contract test for OIP v2 service.

Mimics grading script behavior:
1. Reads model metadata from /v2/models/{name}
2. Uses input signature (name, datatype, shape) to generate valid requests
3. Generates systematic mutations (invalid cases)
4. Verifies:
   - valid requests:    200, finite outputs, probs sum ≈ 1, label = argmax
   - invalid requests:  4xx, not 500
   - mutations of sig:  200 OR 4xx, not 500

Usage:
    python tests/fuzz_contract.py
    python tests/fuzz_contract.py --base-url http://localhost:8080
    python tests/fuzz_contract.py --model-name fraud-ensemble --report docs/fuzz_report.json
    python tests/fuzz_contract.py --verbose
"""

import argparse
import json
import math
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path


# ---------- HTTP client ----------

class OIPClient:
    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body=None, content_type="application/json"):
        url = self.base_url + path
        data = None
        headers = {}
        if body is not None:
            if isinstance(body, (bytes, bytearray)):
                data = body
            elif isinstance(body, str):
                data = body.encode()
            else:
                data = json.dumps(body).encode()
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as e:
            return -1, f"connection error: {e}"

    def get_metadata(self, model_name):
        return self._request("GET", f"/v2/models/{model_name}")

    def get_model_list(self):
        return self._request("GET", "/v2/models")

    def infer(self, model_name, body):
        return self._request("POST", f"/v2/models/{model_name}/infer", body)

    def infer_raw(self, model_name, raw_body):
        return self._request("POST", f"/v2/models/{model_name}/infer", raw_body)


# ---------- metadata ----------

def discover_model_name(client):
    status, body = client.get_model_list()
    if status == 200:
        try:
            data = json.loads(body)
            models = data.get("models") or data.get("models[]") or []
            if models:
                first = models[0]
                if isinstance(first, str):
                    return first
                if isinstance(first, dict):
                    return first.get("name")
        except Exception:
            pass
    return None


def parse_metadata(metadata):
    if "inputs" not in metadata or not metadata["inputs"]:
        raise ValueError("metadata has no 'inputs'")
    inp = metadata["inputs"][0]
    return {
        "name": inp["name"],
        "datatype": inp["datatype"],
        "shape": list(inp["shape"]),
    }


# ---------- request builders ----------

def make_valid(sig, values):
    return {
        "id": "fuzz",
        "inputs": [{
            "name": sig["name"],
            "shape": list(sig["shape"]),
            "datatype": sig["datatype"],
            "data": list(values),
        }],
    }


def make_request(sig, *, shape=None, data=None, name=None, datatype=None,
                 extra_root=None, extra_input=None):
    inp = {
        "name": name if name is not None else sig["name"],
        "shape": shape if shape is not None else list(sig["shape"]),
        "datatype": datatype if datatype is not None else sig["datatype"],
        "data": data if data is not None else [],
    }
    if extra_input:
        inp.update(extra_input)
    req = {"inputs": [inp]}
    if extra_root:
        req.update(extra_root)
    return req


# ---------- valid value patterns ----------

def valid_patterns(n):
    """Return dict name -> list of n valid float32 values."""
    p = {
        "zeros":         [0.0] * n,
        "ones":          [1.0] * n,
        "small_pos":     [1e-6] * n,
        "large_pos":     [1e6] * n,
        "very_large":    [1e10] * n,
        "neg":           [-1.0] * n,
        "neg_large":     [-1e6] * n,
        "neg_very_large": [-1e10] * n,
        "mixed_small":   [1e-3] * n,
        "very_small":    [1e-20] * n,
        "neg_zero":      [-0.0] * n,
        "sparse":        [0.0] * n,
    }
    p["sparse"][0] = 1.0

    for seed in range(5):
        rng = random.Random(seed)
        p[f"rand_u_{seed}"] = [rng.uniform(0, 1) for _ in range(n)]
    for seed in range(5):
        rng = random.Random(seed + 100)
        p[f"rand_n_{seed}"] = [rng.uniform(-1, 1) for _ in range(n)]
    for seed in range(5):
        rng = random.Random(seed + 200)
        p[f"rand_pos_{seed}"] = [rng.uniform(0, 1000) for _ in range(n)]

    return p


# ---------- test cases ----------

def build_cases(sig):
    n = sig["shape"][-1]
    name = sig["name"]
    dt = sig["datatype"]
    shape = list(sig["shape"])
    cases = []

    # ----- valid -----
    for pname, vals in valid_patterns(n).items():
        cases.append(("valid", f"valid:{pname}", make_valid(sig, vals)))

    # ----- invalid: length -----
    cases.append(("invalid", "len:too_short",
                  make_request(sig, data=[0.0] * (n - 1))))
    cases.append(("invalid", "len:too_long",
                  make_request(sig, data=[0.0] * (n + 1))))
    cases.append(("invalid", "len:empty",
                  make_request(sig, data=[])))

    # ----- invalid: NaN / Inf -----
    for bad_name, bad_val in [
        ("nan", float("nan")),
        ("inf", float("inf")),
        ("neg_inf", float("-inf")),
    ]:
        d = [0.0] * n
        d[0] = bad_val
        cases.append(("invalid", f"float:{bad_name}", make_request(sig, data=d)))

    # ----- invalid: data types -----
    for bad_name, bad_val in [("str", "1.0"), ("null", None), ("bool", True)]:
        d = [0.0] * n
        d[0] = bad_val
        cases.append(("invalid", f"data:{bad_name}", make_request(sig, data=d)))

    cases.append(("invalid", "data:dict",
                  {"inputs": [{"name": name, "shape": shape,
                               "datatype": dt, "data": {"a": 1}}]}))

    # ----- invalid: datatype -----
    for wrong in ("INT32", "FP16", "STRING"):
        cases.append(("invalid", f"dtype:{wrong}",
                      make_request(sig, data=[0.0] * n, datatype=wrong)))

    # ----- invalid: name -----
    cases.append(("invalid", "name:wrong",
                  make_request(sig, data=[0.0] * n, name="not-the-input")))

    # ----- invalid: shape -----
    cases.append(("invalid", "shape:wrong_last_minus",
                  make_request(sig, shape=[1, n - 1], data=[0.0] * (n - 1))))
    cases.append(("invalid", "shape:wrong_last_plus",
                  make_request(sig, shape=[1, n + 1], data=[0.0] * (n + 1))))
    cases.append(("invalid", "shape:empty",
                  make_request(sig, shape=[], data=[])))
    cases.append(("invalid", "shape:3d",
                  make_request(sig, shape=[1, 1, n], data=[0.0] * n)))
    cases.append(("invalid", "shape:1d",
                  make_request(sig, shape=[n], data=[0.0] * n)))
    cases.append(("invalid", "shape:zero_dim",
                  make_request(sig, shape=[0, n], data=[])))
    cases.append(("invalid", "shape:negative",
                  make_request(sig, shape=[-1, n], data=[0.0] * n)))
    cases.append(("invalid", "shape:float",
                  {"inputs": [{"name": name, "shape": [1.5, float(n)],
                               "datatype": dt, "data": [0.0] * n}]}))
    cases.append(("invalid", "shape:dict",
                  {"inputs": [{"name": name, "shape": {"a": 1},
                               "datatype": dt, "data": [0.0] * n}]}))

    # ----- invalid: missing fields -----
    cases.append(("invalid", "missing:data",
                  {"inputs": [{"name": name, "shape": shape, "datatype": dt}]}))
    cases.append(("invalid", "missing:shape",
                  {"inputs": [{"name": name, "datatype": dt, "data": [0.0] * n}]}))
    cases.append(("invalid", "missing:name",
                  {"inputs": [{"shape": shape, "datatype": dt, "data": [0.0] * n}]}))
    cases.append(("invalid", "missing:datatype",
                  {"inputs": [{"name": name, "shape": shape, "data": [0.0] * n}]}))
    cases.append(("invalid", "missing:inputs",
                  {"id": "x"}))

    # ----- invalid: inputs count -----
    cases.append(("invalid", "inputs:empty", {"inputs": []}))
    cases.append(("invalid", "inputs:two", {
        "inputs": [
            {"name": name, "shape": shape, "datatype": dt, "data": [0.0] * n},
            {"name": name, "shape": shape, "datatype": dt, "data": [0.0] * n},
        ]
    }))

    # ----- invalid: extra fields -----
    cases.append(("invalid", "extra:root",
                  {**make_valid(sig, [0.0] * n), "bogus": True}))
    cases.append(("invalid", "extra:input",
                  make_request(sig, data=[0.0] * n, extra_input={"extra": 1})))

    # ----- invalid: shape/data mismatch -----
    cases.append(("invalid", "mismatch:shape_21_data_20",
                  make_request(sig, shape=[1, n], data=[0.0] * (n - 1))))
    cases.append(("invalid", "mismatch:shape_21_data_22",
                  make_request(sig, shape=[1, n], data=[0.0] * (n + 1))))

    # ----- invalid: raw JSON -----
    cases.append(("invalid_raw", "json:broken", "{not json"))
    cases.append(("invalid_raw", "json:empty", ""))
    cases.append(("invalid_raw", "json:not_object", "[1, 2, 3]"))

    # ----- mutation: batch != declared (allowed by MAX_BATCH?) -----
    cases.append(("mutation", "batch:2",
                  make_request(sig, shape=[2, n], data=[0.0] * (2 * n))))
    cases.append(("mutation", "batch:4",
                  make_request(sig, shape=[4, n], data=[0.0] * (4 * n))))
    cases.append(("mutation", "batch:100",
                  make_request(sig, shape=[100, n], data=[0.0] * (100 * n))))

    # ----- mutation: FP64 (declared FP32) -----
    cases.append(("mutation", "dtype:FP64",
                  make_request(sig, data=[0.0] * n, datatype="FP64")))

    # ----- mutation: numeric strings in shape (Pydantic lax coerces?) -----
    cases.append(("mutation", "shape:str_numeric",
                  {"inputs": [{"name": name, "shape": ["1", str(n)],
                               "datatype": dt, "data": [0.0] * n}]}))

    # ----- mutation: extreme float32 (may overflow scaler) -----
    cases.append(("mutation", "float:extreme_max32",
                  make_request(sig, data=[3.4e38] * n)))

    return cases


# ---------- checks ----------

def check_valid_outputs(resp_body):
    errors = []
    try:
        data = json.loads(resp_body)
    except Exception as e:
        return [f"response is not valid JSON: {e}"]

    outputs = data.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        return ["response has no 'outputs' list"]

    by_name = {o.get("name"): o for o in outputs if isinstance(o, dict)}

    probs_out = by_name.get("probabilities")
    probs = []
    if probs_out is None:
        errors.append("missing 'probabilities' output")
    else:
        probs = probs_out.get("data", [])
        if len(probs) == 0:
            errors.append("'probabilities.data' is empty")
        elif len(probs) % 2 != 0:
            errors.append(f"'probabilities.data' length {len(probs)} not even")
        else:
            for i in range(0, len(probs), 2):
                p0, p1 = probs[i], probs[i + 1]
                if not (isinstance(p0, (int, float)) and isinstance(p1, (int, float))):
                    errors.append(f"non-numeric probabilities at {i}: {[p0, p1]}")
                    continue
                if not (math.isfinite(p0) and math.isfinite(p1)):
                    errors.append(f"non-finite probabilities at {i}: {[p0, p1]}")
                elif not (0 <= p0 <= 1 and 0 <= p1 <= 1):
                    errors.append(f"probabilities out of [0,1] at {i}: {[p0, p1]}")
                elif abs(p0 + p1 - 1.0) > 1e-4:
                    errors.append(f"probabilities sum != 1 at {i}: {p0 + p1}")

    label_out = by_name.get("label")
    if label_out is None:
        errors.append("missing 'label' output")
    else:
        labels = label_out.get("data", [])
        for i, lbl in enumerate(labels):
            p0 = probs[2 * i] if 2 * i < len(probs) else None
            p1 = probs[2 * i + 1] if 2 * i + 1 < len(probs) else None
            if p0 is not None and p1 is not None:
                expected = 1 if p1 > p0 else 0
                if lbl != expected:
                    errors.append(f"label {lbl} != argmax {expected} at {i}")

    return errors


# ---------- main ----------

def main():
    p = argparse.ArgumentParser(description="Fuzzing contract test for OIP v2 service")
    p.add_argument("--base-url", default="http://localhost:8080")
    p.add_argument("--model-name", default=None,
                   help="if not set: auto-discover via /v2/models, else 'fraud-ensemble'")
    p.add_argument("--report", default=None, help="path to JSON report")
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    client = OIPClient(args.base_url, timeout=args.timeout)

    # 1. Discover model name
    model_name = args.model_name
    if model_name is None:
        discovered = discover_model_name(client)
        if discovered:
            model_name = discovered
            print(f"[discover] model_name={model_name!r} (via GET /v2/models)")
        else:
            model_name = "fraud-ensemble"
            print(f"[discover] /v2/models not available; defaulting to {model_name!r}")

    # 2. Fetch metadata
    status, body = client.get_metadata(model_name)
    if status != 200:
        print(f"FATAL: GET /v2/models/{model_name} -> {status}")
        print(body[:400])
        sys.exit(2)
    try:
        metadata = json.loads(body)
    except Exception as e:
        print(f"FATAL: metadata is not JSON: {e}")
        sys.exit(2)

    sig = parse_metadata(metadata)
    print(f"[metadata] name={sig['name']!r} datatype={sig['datatype']!r} "
          f"shape={sig['shape']}")

    # 3. Warmup
    n = sig["shape"][-1]
    warm = make_valid(sig, [0.0] * n)
    status, _ = client.infer(model_name, warm)
    if status != 200:
        print(f"FATAL: warmup failed: {status}")
        sys.exit(2)

    # 4. Build cases
    cases = build_cases(sig)
    print(f"[cases] generated {len(cases)} cases")

    # 5. Run
    results = []
    failures = []
    n_valid = n_invalid = n_mutation = 0
    n_500 = 0

    for kind, cname, payload in cases:
        if kind == "invalid_raw":
            status, resp_body = client.infer_raw(model_name, payload)
        else:
            status, resp_body = client.infer(model_name, payload)

        if status == 500:
            n_500 += 1

        ok = False
        reason = ""
        if kind == "valid":
            n_valid += 1
            if status == 200:
                errs = check_valid_outputs(resp_body)
                if not errs:
                    ok = True
                else:
                    reason = "; ".join(errs)
            else:
                reason = f"expected 200, got {status}"
        elif kind in ("invalid", "invalid_raw"):
            n_invalid += 1
            if 400 <= status < 500:
                ok = True
            elif status == 500:
                reason = "got 500 (should be 4xx)"
            else:
                reason = f"expected 4xx, got {status}"
        elif kind == "mutation":
            n_mutation += 1
            if status == 200 or (400 <= status < 500):
                ok = True
            elif status == 500:
                reason = "got 500 (should be 200 or 4xx)"
            else:
                reason = f"got {status}"

        results.append({"kind": kind, "name": cname, "status": status, "ok": ok})
        if ok:
            if args.verbose:
                print(f"  [OK ] {kind:10s} {cname:40s} -> {status}")
        else:
            failures.append({
                "kind": kind, "name": cname, "status": status,
                "reason": reason, "body_preview": resp_body[:200],
            })
            print(f"  [ERR] {kind:10s} {cname:40s} -> {status}  {reason}")

    # 6. Summary
    total = len(results)
    passed = sum(1 for r in results if r["ok"])
    print()
    print("=" * 70)
    print(f"Total cases:  {total}")
    print(f"  valid:     {n_valid}    (must be 200 + finite outputs)")
    print(f"  invalid:   {n_invalid}    (must be 4xx, not 500)")
    print(f"  mutation:  {n_mutation}    (must be 200 or 4xx, not 500)")
    print(f"Passed:       {passed}")
    print(f"Failed:       {total - passed}")
    print(f"Got 500s:     {n_500}")
    if failures:
        print("\nFailures:")
        for f in failures[:20]:
            print(f"  - [{f['kind']}] {f['name']}: {f['reason']}")
            print(f"    body: {f['body_preview']!r}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
    print("=" * 70)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        report = {
            "model_name": model_name,
            "signature": sig,
            "summary": {
                "total": total,
                "valid": n_valid,
                "invalid": n_invalid,
                "mutation": n_mutation,
                "passed": passed,
                "failed": total - passed,
                "got_500": n_500,
            },
            "failures": failures,
            "results": results,
        }
        Path(args.report).write_text(json.dumps(report, indent=2))
        print(f"Report: {args.report}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()