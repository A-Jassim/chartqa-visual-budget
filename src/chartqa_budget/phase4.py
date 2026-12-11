"""Hardware transfer benchmark for ChartQA visual token budgets.

Source artifacts are external. Analysis writes local files only.
"""

import gc
import hashlib
import io
import json
import platform
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from .metrics import exact_pair
from .metrics import exact_score as score
from .metrics import extract_features as features

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
DATASET = "HuggingFaceM4/ChartQA"
DATASET_REV = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
FILES = (
    "examples.json",
    "cohort_identity.json",
    "phase3_manifest.json",
    "folds.csv",
    "routes.csv",
    "phase3_results.csv",
    "phase3_report.json",
    "question_image-fold0.npz",
    "question_image-fold1.npz",
    "question_image-fold2.npz",
    "question_image-fold3.npz",
    "question_image-fold4.npz",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_hash(image):
    image = image.convert("RGB")
    payload = str(image.size).encode() + image.tobytes()
    return hashlib.sha256(payload).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prepare_main(out="data/phase4", n_images=200):
    from datasets import Image as HFImage
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    args = SimpleNamespace(out=out, n_images=n_images)
    if not 1 <= args.n_images <= 5000:
        raise ValueError("--n-images must be between 1 and 5000.")
    root = Path(args.out)
    source = root / "source"
    images = root / "images"
    source.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    missing = [name for name in FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Restore the phase 3 artifacts under {source}: {', '.join(missing)}"
        )
    identity = json.loads((source / "cohort_identity.json").read_text(encoding="utf-8"))
    assert sha(source / "examples.json") == identity["sha256"]
    previous_manifest = json.loads((source / "phase3_manifest.json").read_text(encoding="utf-8"))
    for name in ["folds.csv", "routes.csv"] + [f"question_image-fold{i}.npz" for i in range(5)]:
        original_key = f"models/{name}" if name.endswith(".npz") else name
        assert sha(source / name) == previous_manifest[original_key], name
    examples = json.loads((source / "examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 5009
    assert len({e["image_sha256"] for e in examples}) == 5000
    folds = pd.read_csv(source / "folds.csv", dtype={"example_id": str})
    routes = pd.read_csv(source / "routes.csv", dtype={"example_id": str})
    assert not folds.example_id.duplicated().any()
    assert not routes.example_id.duplicated().any()
    fold_lookup = folds.set_index("example_id")
    route_lookup = routes.set_index("example_id")
    hashes = sorted(
        {e["image_sha256"] for e in examples},
        key=lambda h: hashlib.sha256(("phase4-v1:" + h).encode()).hexdigest(),
    )
    selected_hashes = set(hashes[: args.n_images])
    selected = []
    for e in examples:
        if e["image_sha256"] not in selected_hashes:
            continue
        e = dict(e)
        eid = str(e["example_id"])
        assert fold_lookup.loc[eid, "image_sha256"] == e["image_sha256"]
        e["example_id"] = eid
        e["fold"] = int(fold_lookup.loc[eid, "fold"])
        e["expected_budget"] = int(route_lookup.loc[eid, "question_image_budget"])
        assert e["expected_budget"] in (256, 512)
        assert e["source_split"] in ("train", "val")
        selected.append(e)
    selected.sort(key=lambda e: e["example_id"])
    existing = root / "examples.json"
    if existing.exists():
        assert json.loads(existing.read_text(encoding="utf-8")) == selected, (
            "This directory contains a different cohort. Choose a different --out."
        )
    repo_files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REV)
    for split in ("train", "val"):
        needed = [e for e in selected if e["source_split"] == split]
        if not needed:
            continue
        files = sorted(
            (f for f in repo_files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        )
        assert files
        paths = [
            hf_hub_download(DATASET, f, repo_type="dataset", revision=DATASET_REV) for f in files
        ]
        ds = load_dataset("parquet", data_files={split: paths}, split=split).cast_column(
            "image", HFImage(decode=False)
        )
        for e in needed:
            destination = images / (e["image_sha256"] + ".png")
            if not destination.exists():
                row = ds[int(e["source_index"])]
                assert row["query"] == e["question"]
                assert row["label"] == e["label"]
                item = row["image"]
                src = io.BytesIO(item["bytes"]) if item.get("bytes") is not None else item["path"]
                with Image.open(src) as im:
                    rgb = im.convert("RGB")
                    assert pixel_hash(rgb) == e["image_sha256"]
                    rgb.save(destination)
            with Image.open(destination) as im:
                assert pixel_hash(im) == e["image_sha256"]
        del ds
    write_json(existing, selected)
    provenance = {
        "protocol": "phase4-v1",
        "model": MODEL,
        "model_revision": MODEL_REV,
        "dataset": DATASET,
        "dataset_revision": DATASET_REV,
        "images": args.n_images,
        "questions": len(selected),
        "scope": "phase3_development_subset_hardware_transfer",
        "metric": "format_normalized_exact_v1",
        "controller": "question_image_out_of_fold_frozen",
        "source_sha256": {name: sha(source / name) for name in FILES},
    }
    write_json(root / "provenance.json", provenance)
    print(json.dumps(provenance, indent=2))


def route(model, image, question):
    x = features(image, question)[model["columns"].astype(int)]
    gain = (x - model["mean"]) / model["scale"] @ model["coef"] + model["intercept"]
    return 512 if float(gain) > float(model["threshold"]) else 256


def tests():
    for a, b, expected in [
        ("2019", "2017", False),
        ("100", "104", False),
        ("100", "100.0", True),
        ("8579", "8 579", True),
        ("1234567", "1,234,567", True),
        ("12", "1 2", False),
        ("50", "50%", False),
        ("50%", "50.0%", True),
        ("0.15", "15%", False),
        ("nan", "nan", False),
        ("Blue", " blue ", True),
    ]:
        assert exact_pair(a, b) == expected, (a, b)


def environment():
    import psutil
    import torch

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "ram_total_gib": psutil.virtual_memory().total / 2**30,
    }
    try:
        env["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=15
        )
    except Exception as exc:
        env["nvidia_smi_error"] = str(exc)
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        env.update(
            gpu=prop.name,
            capability=list(torch.cuda.get_device_capability(0)),
            vram_total_gib=prop.total_memory / 2**30,
            compiled_architectures=torch.cuda.get_arch_list(),
        )
    return env


def cuda_smoke():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible.")
    for dtype in (torch.float32, torch.float16):
        x = torch.randn(128, 128, device="cuda", dtype=dtype)
        y = x @ x.T
        torch.cuda.synchronize()
        assert torch.isfinite(y).all().item()
    del x, y
    torch.cuda.empty_cache()


def nf4_smoke():
    import bitsandbytes as bnb
    import torch

    layer = bnb.nn.Linear4bit(
        64, 32, bias=False, compute_dtype=torch.float16, quant_type="nf4", compress_statistics=True
    ).to("cuda")
    with torch.inference_mode():
        y = layer(torch.randn(2, 64, device="cuda", dtype=torch.float16))
        torch.cuda.synchronize()
        assert torch.isfinite(y).all().item()
    del layer, y
    gc.collect()
    torch.cuda.empty_cache()


class Telemetry:
    """NVML board-wide GPU memory and power telemetry (not single-process)."""

    def __init__(self, enabled):
        self.samples = []
        self.error = None
        self.event = threading.Event()
        self.thread = None
        self.nv = None
        if not enabled:
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.thread = threading.Thread(target=self.loop, daemon=True)
        except Exception as exc:
            self.error = str(exc)

    def sample(self):
        t = time.perf_counter()
        try:
            mem = self.nv.nvmlDeviceGetMemoryInfo(self.handle).used / 2**30
        except Exception:
            mem = None
        try:
            power = self.nv.nvmlDeviceGetPowerUsage(self.handle) / 1000
        except Exception:
            power = None
        self.samples.append((t, mem, power))

    def loop(self):
        while not self.event.wait(0.02):
            self.sample()

    def start(self):
        if self.thread:
            self.sample()
            self.thread.start()

    def stop(self, start, end):
        if not self.thread:
            return {
                "nvml_peak_board_gib": None,
                "gpu_board_energy_j_est": None,
                "telemetry_error": self.error,
            }
        self.event.set()
        self.thread.join()
        self.sample()
        self.nv.nvmlShutdown()
        memory = [m for t, m, p in self.samples if m is not None]
        power = [(t, p) for t, m, p in self.samples if p is not None]
        energy = None
        if len(power) >= 2:
            ts, ps = np.asarray(power).T
            inside = (ts > start) & (ts < end)
            tx = np.r_[start, ts[inside], end]
            px = np.r_[np.interp(start, ts, ps), ps[inside], np.interp(end, ts, ps)]
            energy = float(np.trapezoid(px, tx))
        return {
            "nvml_peak_board_gib": max(memory) if memory else None,
            "gpu_board_energy_j_est": energy,
            "telemetry_error": self.error,
        }


def append_jsonl(path, row):
    import os

    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_controllers(source):
    controllers = {}
    for fold in range(5):
        with np.load(source / f"question_image-fold{fold}.npz", allow_pickle=False) as z:
            controllers[fold] = {k: z[k].copy() for k in z.files}
    return controllers


def verify_data(root, examples, controllers):
    for e in examples:
        with Image.open(root / "images" / (e["image_sha256"] + ".png")) as im:
            im = im.convert("RGB")
            assert pixel_hash(im) == e["image_sha256"]
            decision = route(controllers[e["fold"]], im, e["question"])
            assert decision == e["expected_budget"], (
                "Controller does not reproduce phase 3 routing",
                e["example_id"],
            )


def load_model(mode):
    import torch
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    kwargs = {
        "revision": MODEL_REV,
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
    }
    if mode == "cpu_fp32":
        kwargs.update(torch_dtype=torch.float32, device_map={"": "cpu"})
    else:
        kwargs.update(torch_dtype=torch.float16, device_map={"": 0})
        if mode.startswith("nf4"):
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float32 if mode == "nf4_fp32" else torch.float16,
            )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, **kwargs).eval()
    return model


def infer(model, processors, controller, example, policy, root, gpu):
    import psutil
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class FiniteLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("Non-finite logits detected.")
            return scores

    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated() / 2**30
    else:
        baseline = None
    monitor = Telemetry(gpu)
    monitor.start()
    start = time.perf_counter()
    try:
        with Image.open(root / "images" / (example["image_sha256"] + ".png")) as source_image:
            im = source_image.convert("RGB")
        route_start = time.perf_counter()
        if policy == "adaptive":
            budget = route(controller, im, example["question"])
        else:
            budget = int(policy)
        controller_s = time.perf_counter() - route_start
        processor = processors[budget]
        message = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": example["question"]
                        + "\nAnswer with only the final answer, without explanation.",
                    },
                ],
            }
        ]
        prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[im], return_tensors="pt", padding=True)
        grid = inputs["image_grid_thw"][0]
        merge = int(processor.image_processor.merge_size)
        visual_tokens = int(grid.prod().item()) // (merge * merge)
        assert 0 < visual_tokens <= budget, (visual_tokens, budget)
        image_token = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        assert int((inputs["input_ids"] == image_token).sum()) == visual_tokens
        device = "cuda:0" if gpu else "cpu"
        inputs = inputs.to(device)
        if gpu:
            torch.cuda.synchronize()
        generation_start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=64,
                use_cache=True,
                logits_processor=LogitsProcessorList([FiniteLogits()]),
            )
        if gpu:
            torch.cuda.synchronize()
        generation_end = time.perf_counter()
        generated = output[0, inputs["input_ids"].shape[1] :]
        token_ids = generated.detach().cpu().tolist()
        prediction = processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        truncated = len(token_ids) >= 64 and (not token_ids or token_ids[-1] not in eos)
        end = time.perf_counter()
        result = {
            "budget": budget,
            "visual_tokens": visual_tokens,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": len(token_ids),
            "prediction": prediction,
            "correct": score(example["label"], prediction),
            "truncated": truncated,
            "controller_s": controller_s if policy == "adaptive" else 0.0,
            "preprocess_transfer_s": generation_start - start,
            "generate_s": generation_end - generation_start,
            "e2e_s": end - start,
            "baseline_allocated_gib": baseline,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if gpu else None,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if gpu else None,
            "rss_after_gib": psutil.Process().memory_info().rss / 2**30,
        }
        result["incremental_peak_gib"] = result["peak_allocated_gib"] - baseline if gpu else None
        return result
    finally:
        end_for_monitor = time.perf_counter()
        telemetry = monitor.stop(start, end_for_monitor)
        if "result" in locals():
            result.update(telemetry)


def diagnose(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    for name, function in [("cuda_smoke", cuda_smoke), ("nf4_smoke", nf4_smoke)]:
        try:
            function()
            env[name] = {"status": "passed"}
        except Exception as exc:
            env[name] = {"status": "failed", "error": repr(exc)}
    env["llm_int8_support"] = (
        "supported_hardware_candidate"
        if env.get("capability", [0, 0]) >= [7, 5]
        else "unsupported_hardware"
    )
    write_json(out / "diagnostic.json", env)
    print(json.dumps(env, indent=2))


def run(args):
    import torch
    from transformers import AutoProcessor

    tests()
    root, out = (Path(args.data), Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    write_json(out / "environment.json", env)
    if args.mode == "int8":
        write_json(
            out / "status.json",
            {"status": "not_run", "reason": "LLM.int8 is not supported on GTX 1060 / Pascal"},
        )
        print("INT8 recorded as unsupported on this GPU without model load.")
        return
    gpu = args.mode != "cpu_fp32"
    if gpu:
        if args.expected_gpu.lower() not in env.get("gpu", "").lower():
            raise RuntimeError(f"Expected GPU: {args.expected_gpu}; detected: {env.get('gpu')}")
        cuda_smoke()
        if args.mode.startswith("nf4"):
            nf4_smoke()
    examples = json.loads((root / "examples.json").read_text(encoding="utf-8"))
    controllers = load_controllers(root / "source")
    verify_data(root, examples, controllers)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.set_num_threads(args.cpu_threads)
    policies = ["256", "512", "adaptive"]
    settings = {
        "protocol": "phase4-v1",
        "mode": args.mode,
        "model": MODEL,
        "revision": MODEL_REV,
        "cohort_sha256": sha(root / "examples.json"),
        "provenance_sha256": sha(root / "provenance.json"),
        "script_sha256": sha(__file__),
        "repeats": args.repeats,
        "max_new_tokens": 64,
        "attention": "eager",
        "batch_size": 1,
        "policies": policies,
        "cpu_threads": args.cpu_threads,
        "gpu": env.get("gpu") if gpu else None,
        "torch": torch.__version__,
        "metric": "format_normalized_exact_v1",
        "finite_logits_check": True,
        "telemetry_period_s": 0.02,
    }
    config_path = out / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == settings, (
            "Configuration mismatch: use a new --out directory."
        )
    else:
        write_json(config_path, settings)
    (out / "requirements.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )
    log = out / "measurements.jsonl"
    completed = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["status"] == "ok":
                completed.add((row["example_id"], row["policy"], row["repeat"]))
    processors = {
        b: AutoProcessor.from_pretrained(
            MODEL,
            revision=MODEL_REV,
            min_pixels=4 * 28 * 28,
            max_pixels=b * 28 * 28,
            trust_remote_code=False,
        )
        for b in (256, 512)
    }
    stage = "load"
    try:
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start_load = time.perf_counter()
        model = load_model(args.mode)
        if gpu:
            torch.cuda.synchronize()
        quantized_names = []
        if args.mode.startswith("nf4"):
            import bitsandbytes as bnb

            quantized_names = [
                name
                for name, module in model.named_modules()
                if isinstance(module, bnb.nn.Linear4bit)
            ]
            assert quantized_names, "No NF4 quantized layers detected."
        write_json(
            out / "load.json",
            {
                "seconds": time.perf_counter() - start_load,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if gpu else None,
                "quantized_modules": quantized_names,
                "device_map": {k: str(v) for k, v in getattr(model, "hf_device_map", {}).items()},
                "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
            },
        )
        expected_device = "cuda" if gpu else "cpu"
        assert all((p.device.type == expected_device for p in model.parameters()))
        stage = "warmup"
        for e in examples[:2]:
            for policy in policies:
                infer(model, processors, controllers[e["fold"]], e, policy, root, gpu)
        stage = "measure"
        for repeat in range(args.repeats):
            tasks = [(e, p) for e in examples for p in policies]
            random.Random(4200 + repeat).shuffle(tasks)
            for e, policy in tasks:
                key = (e["example_id"], policy, repeat)
                if key in completed:
                    continue
                row = {
                    "example_id": e["example_id"],
                    "image_sha256": e["image_sha256"],
                    "fold": e["fold"],
                    "policy": policy,
                    "repeat": repeat,
                    "mode": args.mode,
                }
                try:
                    row.update(
                        infer(model, processors, controllers[e["fold"]], e, policy, root, gpu)
                    )
                    row["status"] = "ok"
                except Exception as exc:
                    row.update(status="error", error=repr(exc))
                    append_jsonl(log, row)
                    raise
                append_jsonl(log, row)
                completed.add(key)
                print(
                    len(completed),
                    "/",
                    len(examples) * 3 * args.repeats,
                    args.mode,
                    policy,
                    round(row["e2e_s"], 3),
                    flush=True,
                )
        write_json(
            out / "status.json", {"status": "complete", "successful_measurements": len(completed)}
        )
    except Exception as exc:
        write_json(
            out / "status.json",
            {
                "status": "failed",
                "stage": stage,
                "error": repr(exc),
                "oom": isinstance(exc, torch.OutOfMemoryError)
                or "out of memory" in str(exc).lower(),
                "traceback": traceback.format_exc(),
                "successful_measurements": len(completed),
            },
        )
        raise


def bootstrap_mean(values, seed=42, repeats=2000):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise ValueError("At least two images are required for bootstrap.")
    rng = np.random.default_rng(seed)
    estimates = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(repeats)]
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(estimates, 0.025)),
        "ci_high": float(np.quantile(estimates, 0.975)),
    }


def read_run(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "complete":
        raise ValueError(f"{path}: incomplete run; see status.json.")
    rows = [
        json.loads(line)
        for line in (path / "measurements.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    raw = pd.DataFrame([r for r in rows if r["status"] == "ok"])
    raw = raw.drop_duplicates(["example_id", "policy", "repeat"], keep="last")
    counts = raw.groupby(["example_id", "policy"]).repeat.nunique()
    assert (counts == config["repeats"]).all()
    assert set(raw.policy) == {"256", "512", "adaptive"}
    by_policy = {p: set(raw.loc[raw.policy == p, "example_id"]) for p in ("256", "512", "adaptive")}
    assert by_policy["256"] == by_policy["512"] == by_policy["adaptive"]
    first = raw.sort_values("repeat").drop_duplicates(["example_id", "policy"])
    latency = raw.groupby(["example_id", "policy"]).e2e_s.mean()
    first = first.set_index(["example_id", "policy"])
    first["latency_mean_s"] = latency
    first["unstable"] = raw.groupby(["example_id", "policy"]).prediction.nunique() > 1
    first = first.reset_index()
    groups = first.groupby(["image_sha256", "policy"])[
        ["correct", "visual_tokens", "latency_mean_s"]
    ].mean()
    vectors = {p: groups.xs(p, level="policy").sort_index() for p in ("256", "512", "adaptive")}
    return (config, raw, first, vectors)


def analyse_main(
    runs, out="results/phase4_analysis", hourly_rate_eur=None, electricity_eur_kwh=None
):
    args = SimpleNamespace(
        runs=runs, out=out, hourly_rate_eur=hourly_rate_eur, electricity_eur_kwh=electricity_eur_kwh
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, comparisons = ([], [])
    loaded = {}
    configs = {}
    for run_path in args.runs:
        config, raw, first, vectors = read_run(run_path)
        mode = config["mode"]
        if mode in loaded:
            raise ValueError("Two runs share the same mode: analyze sessions separately.")
        loaded[mode], configs[mode] = (vectors, config)
        for policy in ("256", "512", "adaptive"):
            rows = raw[raw.policy == policy]
            one = first[first.policy == policy]
            v = vectors[policy]
            acc = bootstrap_mean(v.correct.to_numpy())
            row = {
                "mode": mode,
                "policy": policy,
                "images": len(v),
                "questions": len(one),
                "accuracy": acc["estimate"],
                "accuracy_ci_low": acc["ci_low"],
                "accuracy_ci_high": acc["ci_high"],
                "visual_tokens_mean": float(v.visual_tokens.mean()),
                "e2e_image_weighted_mean_s": float(v.latency_mean_s.mean()),
                "e2e_request_p50_s": float(rows.e2e_s.quantile(0.5)),
                "e2e_request_p95_s": float(rows.e2e_s.quantile(0.95)),
                "generate_mean_s": float(rows.generate_s.mean()),
                "controller_mean_s": float(rows.controller_s.mean()),
                "output_tokens_mean": float(rows.output_tokens.mean()),
                "truncated_requests": int(rows.truncated.sum()),
                "unstable_questions": int(one.unstable.sum()),
                "peak_allocated_gib": float(rows.peak_allocated_gib.max())
                if rows.peak_allocated_gib.notna().any()
                else None,
                "peak_reserved_gib": float(rows.peak_reserved_gib.max())
                if rows.peak_reserved_gib.notna().any()
                else None,
                "nvml_sampled_peak_board_gib": float(rows.nvml_peak_board_gib.max())
                if rows.nvml_peak_board_gib.notna().any()
                else None,
            }
            row["assumed_compute_eur_per_1000"] = (
                1000 * row["e2e_image_weighted_mean_s"] * args.hourly_rate_eur / 3600
                if args.hourly_rate_eur is not None
                else None
            )
            energy = rows.gpu_board_energy_j_est
            row["gpu_board_j_est_mean"] = float(energy.mean()) if energy.notna().all() else None
            row["gpu_only_electricity_eur_per_1000_est"] = (
                1000 * row["gpu_board_j_est_mean"] / 3600000 * args.electricity_eur_kwh
                if row["gpu_board_j_est_mean"] is not None and args.electricity_eur_kwh is not None
                else None
            )
            summaries.append(row)
        for candidate in ("256", "adaptive"):
            a = vectors[candidate]
            b = vectors["512"]
            assert a.index.equals(b.index)
            delta = bootstrap_mean((a.correct - b.correct).to_numpy())
            time_delta = bootstrap_mean((a.latency_mean_s - b.latency_mean_s).to_numpy())
            comparisons.append(
                {
                    "comparison": f"{mode}:{candidate}-512",
                    "effect": "token_policy_at_fixed_quantization",
                    "accuracy_delta": delta["estimate"],
                    "accuracy_ci_low": delta["ci_low"],
                    "accuracy_ci_high": delta["ci_high"],
                    "noninferiority_1pp_supported": delta["ci_low"] >= -0.01,
                    "latency_delta_s": time_delta["estimate"],
                    "latency_ci_low_s": time_delta["ci_low"],
                    "latency_ci_high_s": time_delta["ci_high"],
                    "tokens_saved_fraction": float(
                        1 - a.visual_tokens.mean() / b.visual_tokens.mean()
                    ),
                    "latency_saved_fraction": float(
                        1 - a.latency_mean_s.mean() / b.latency_mean_s.mean()
                    ),
                }
            )
    if "fp16" in loaded and "nf4_fp16" in loaded:
        a, b = (configs["fp16"], configs["nf4_fp16"])
        for key in [
            "cohort_sha256",
            "revision",
            "gpu",
            "torch",
            "cpu_threads",
            "repeats",
            "attention",
            "max_new_tokens",
        ]:
            assert a[key] == b[key], f"Uncontrolled comparison mismatch: {key}"
        for policy in ("256", "512", "adaptive"):
            full = loaded["fp16"][policy]
            quant = loaded["nf4_fp16"][policy]
            assert full.index.equals(quant.index)
            delta = bootstrap_mean((quant.correct - full.correct).to_numpy())
            latency = bootstrap_mean((quant.latency_mean_s - full.latency_mean_s).to_numpy())
            comparisons.append(
                {
                    "comparison": f"nf4_fp16-fp16:{policy}",
                    "effect": "quantization_at_fixed_policy",
                    "accuracy_delta": delta["estimate"],
                    "accuracy_ci_low": delta["ci_low"],
                    "accuracy_ci_high": delta["ci_high"],
                    "latency_delta_s": latency["estimate"],
                    "latency_ci_low_s": latency["ci_low"],
                    "latency_ci_high_s": latency["ci_high"],
                }
            )
        f = loaded["fp16"]
        q = loaded["nf4_fp16"]
        interaction = q["256"].correct - q["512"].correct - (f["256"].correct - f["512"].correct)
        result = bootstrap_mean(interaction.to_numpy())
        comparisons.append(
            {
                "comparison": "(NF4_256-NF4_512)-(FP16_256-FP16_512)",
                "effect": "quantization_x_tokens_interaction",
                "accuracy_delta": result["estimate"],
                "accuracy_ci_low": result["ci_low"],
                "accuracy_ci_high": result["ci_high"],
            }
        )
    summary = pd.DataFrame(summaries)
    comparison = pd.DataFrame(comparisons)
    summary.to_csv(out / "summary.csv", index=False)
    comparison.to_csv(out / "comparisons.csv", index=False)
    report = {
        "status": "analysis_complete",
        "metric": "format_normalized_exact_v1",
        "scope": "phase3 development cohort; not independent final test",
        "bootstrap": "paired image bootstrap, conditional on frozen phase3 fits",
        "primary": "nf4_fp16 adaptive versus nf4_fp16 fixed512",
        "noninferiority_margin": 0.01,
        "quantization_causal_comparison_available": "fp16" in loaded and "nf4_fp16" in loaded,
        "hourly_rate_eur_assumption": args.hourly_rate_eur,
        "electricity_eur_kwh_assumption": args.electricity_eur_kwh,
        "limitations": [
            "Hardware service instrumented with per-token finite-logit checks.",
            "NVML power is sampled GPU-board power, not whole-system energy.",
            "GPU board memory includes other processes and Windows display.",
            "No claim of semantic accuracy from exact normalized matching.",
            "Repeated questions and repeats are not independent images.",
            "Cross-hardware T4/GTX comparisons are not quantization-only effects.",
            "CPU FP32 is a separate fallback, not an FP16 GPU control.",
            "CI does not include retraining variability or session-to-session drift.",
        ],
        "runs": {
            str(Path(p)): configs[json.loads((Path(p) / "config.json").read_text())["mode"]]
            for p in args.runs
        },
    }
    write_json(out / "report.json", report)
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
