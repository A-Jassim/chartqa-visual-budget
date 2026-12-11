"""Native-default ChartQA extension. No test split is opened. See README.md."""

import argparse
import ast
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .metrics import exact_score, extract_features

BASE = Path("data/native_default_baseline")
SRC = BASE / "sources"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
DREV = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
SUFFIX = "\nAnswer with only the final answer, without explanation."
POLICIES = ["native_default", "cap256", "cap512", "cap1024", "adaptive_oof"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def encoded(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(encoded(x)).hexdigest()


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_bytes(encoded(x))
    q.replace(p)
    assert p.read_bytes() == encoded(x)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def image_hash(im):
    im = im.convert("RGB")
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def inputs():
    for p, h in read(BASE / "source_manifest.json").items():
        # Historical manifests were exported on Windows.
        path = BASE / p.replace("\\", "/")
        assert sha(path) == h, p
    examples = read(SRC / "examples.json")
    assert sha(SRC / "examples.json") == read(SRC / "cohort_identity.json")["sha256"]
    assert len(examples) == 5009 and len({e["example_id"] for e in examples}) == 5009
    assert len({e["image_sha256"] for e in examples}) == 5000
    assert {e["source_split"] for e in examples} == {"val", "train"}
    assert len({e["image_sha256"] for e in examples if e["source_split"] == "val"}) == 191
    assert len({e["image_sha256"] for e in examples if e["source_split"] == "train"}) == 4809
    routes = pd.read_csv(SRC / "routes.csv").set_index("example_id", verify_integrity=True)
    assert set(routes.index) == {e["example_id"] for e in examples}
    for e in examples:
        assert routes.loc[e["example_id"], "image_sha256"] == e["image_sha256"]
    return examples, routes


def historical():
    examples, routes = inputs()
    by = {e["example_id"]: e for e in examples}
    raw = pd.read_csv(SRC / "samples_raw.csv", dtype=str, keep_default_na=False)
    assert len(raw) == 20036 and not raw.duplicated(["example_id", "budget"]).any()
    rows = []
    for r in raw.itertuples():
        e = by[r.example_id]
        ms = json.loads(r.measurements)
        b = int(r.budget)
        assert e["question"] == r.question and e["label"] == ast.literal_eval(r.label)
        assert e["image_sha256"] == r.image_sha256 and len(ms) == 3
        assert r.prediction == ms[0]["prediction"]
        assert all(m["visual_tokens"] == int(r.visual_tokens) for m in ms)
        rows.append(
            dict(
                example_id=r.example_id,
                image_sha256=r.image_sha256,
                budget=b,
                correct=exact_score(e["label"], r.prediction),
                visual_tokens=int(r.visual_tokens),
                prediction=r.prediction,
                latency=np.mean([m["e2e_s"] for m in ms]),
            )
        )
    f = pd.DataFrame(rows)
    assert set(zip(f.example_id, f.budget)) == {
        (e["example_id"], b) for e in examples for b in [128, 256, 512, 1024]
    }
    policies = {f"cap{b}": f[f.budget == b].copy() for b in [128, 256, 512, 1024]}
    sel = f.example_id.map(routes.question_image_budget).astype(int) == f.budget
    policies["adaptive_oof"] = f[sel].copy()
    return policies


def audit(out):
    out.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(SRC / "results.csv").set_index("policy")
    summary = []
    for name, f in historical().items():
        g = f.groupby("image_sha256")[["correct", "visual_tokens"]].mean()
        old = "question_image" if name == "adaptive_oof" else name.replace("cap", "fixed_")
        assert abs(g.correct.mean() - ref.loc[old, "accuracy"]) < 1e-12
        assert abs(g.visual_tokens.mean() - ref.loc[old, "tokens_mean"]) < 1e-10
        summary.append(
            dict(
                policy=name,
                accuracy=g.correct.mean(),
                accuracy_per_question=f.correct.mean(),
                tokens_mean=g.visual_tokens.mean(),
                status="historical_recomputed",
            )
        )
    pd.DataFrame(summary).to_csv(out / "historical_verified.csv", index=False)
    save(
        out / "source_audit.json",
        dict(
            status="passed",
            questions=5009,
            images=5000,
            pairs=20036,
            metric="format_normalized_exact_v1",
            weighting="equal image weight",
            gpu_inferences=0,
        ),
    )
    print(pd.DataFrame(summary).to_string(index=False))


def processors(bounded=None):
    from transformers import AutoProcessor

    # Crucial: NO min_pixels, max_pixels, size or use_fast override in native factory call.
    native = AutoProcessor.from_pretrained(MODEL, revision=REV)
    explicit_slow = AutoProcessor.from_pretrained(MODEL, revision=REV, use_fast=False)
    assert type(native.image_processor) is type(explicit_slow.image_processor)
    assert native.image_processor.to_dict() == explicit_slow.image_processor.to_dict()
    assert native.image_processor.min_pixels == 3136
    assert native.image_processor.max_pixels == 12845056
    p = {"native_default": native}
    for b in [256, 512, 1024]:
        p[f"cap{b}"] = AutoProcessor.from_pretrained(
            MODEL, revision=REV, use_fast=False, min_pixels=3136, max_pixels=b * 784
        )
    if bounded:
        assert 1024 < bounded < 16384
        p[f"bounded_{bounded}"] = AutoProcessor.from_pretrained(
            MODEL, revision=REV, use_fast=False, min_pixels=3136, max_pixels=bounded * 784
        )
    return p


def encode(p, im, question):
    prompt = p.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question + SUFFIX}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    x = p(text=[prompt], images=[im], return_tensors="pt")
    grid = x["image_grid_thw"]
    patches = int(grid.prod())
    tokens = patches // 4
    assert tuple(grid.shape) == (1, 3) and int(grid[0, 0]) == 1
    assert (grid[0, 1:] % 2 == 0).all() and tuple(x["pixel_values"].shape) == (patches, 1176)
    iid = p.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert int((x["input_ids"] == iid).sum()) == tokens
    return x, dict(
        image_grid_thw=grid.tolist(),
        raw_patches=patches,
        visual_tokens=tokens,
        input_tokens=int(x["input_ids"].shape[1]),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    )


def prepare(args):
    from datasets import Image as HFImage
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    examples, _ = inputs()
    args.images.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files("HuggingFaceM4/ChartQA", repo_type="dataset", revision=DREV)
    provenance = []
    # Explicit parquet selection prevents datasets from implicitly downloading test.
    for split in ["val", "train"]:
        selected = sorted(
            f for f in files if f.startswith("data/" + split + "-") and f.endswith(".parquet")
        )
        assert selected
        paths = [
            hf_hub_download("HuggingFaceM4/ChartQA", f, repo_type="dataset", revision=DREV)
            for f in selected
        ]
        provenance.extend(dict(file=f, sha256=sha(p)) for f, p in zip(selected, paths))
        ds = load_dataset("parquet", data_files={split: paths}, split=split).cast_column(
            "image", HFImage(decode=False)
        )
        for e in examples:
            if e["source_split"] != split:
                continue
            row = ds[e["source_index"]]
            assert row["query"] == e["question"] and row["label"] == e["label"]
            item = row["image"]
            src = io.BytesIO(item["bytes"]) if item.get("bytes") is not None else item["path"]
            with Image.open(src) as im:
                rgb = im.convert("RGB")
                assert image_hash(rgb) == e["image_sha256"]
                dest = args.images / e["image"]
                if not dest.exists():
                    rgb.save(dest)
                with Image.open(dest) as cached:
                    assert image_hash(cached) == e["image_sha256"]
        del ds
    ps = processors(args.bounded)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "dataset_files.json", provenance)
    save(
        args.out / "processors.json",
        {
            k: dict(
                class_name=type(p.image_processor).__name__,
                image_processor=p.image_processor.to_dict(),
                chat_template=p.chat_template,
            )
            for k, p in ps.items()
        },
    )
    rows = []
    for i, e in enumerate(examples):
        with Image.open(args.images / e["image"]) as im:
            rgb = im.convert("RGB")
            assert image_hash(rgb) == e["image_sha256"]
            for name, p in ps.items():
                x, info = encode(p, rgb, e["question"])
                del x
                rows.append(
                    dict(
                        example_id=e["example_id"],
                        image_sha256=e["image_sha256"],
                        split=e["source_split"],
                        subset=e.get("subset", "unknown"),
                        width=im.width,
                        height=im.height,
                        policy=name,
                        **info,
                    )
                )
        if i % 250 == 0:
            print("CPU preprocessing", i, "/5009", flush=True)
    pf = pd.DataFrame(rows)
    pf.to_csv(args.out / "preflight.csv", index=False)
    # Stratified deterministic pilot: split x subset x native token quintile + largest sequences.
    f = pf[pf.policy == "native_default"].copy()
    f["size_bin"] = pd.qcut(f.visual_tokens.rank(method="first"), 5, labels=False)
    chosen = []
    for _, g in f.groupby(["split", "subset", "size_bin"]):
        chosen += (
            g.sort_values("example_id").sample(min(2, len(g)), random_state=42).example_id.tolist()
        )
    chosen += (
        f.nlargest(8, "visual_tokens").example_id.tolist()
        + f.nlargest(8, "input_tokens").example_id.tolist()
    )
    save(args.out / "sanity_ids.json", sorted(set(chosen)))
    summary = {}
    for name, g in pf.groupby("policy"):
        v = g.groupby("image_sha256").visual_tokens.mean()
        summary[name] = dict(
            mean=float(v.mean()),
            p50=float(v.median()),
            p95=float(v.quantile(0.95)),
            maximum=int(v.max()),
        )
    save(args.out / "token_summary.json", summary)
    print(json.dumps(summary, indent=2))


def environment():
    import importlib.metadata as md
    import subprocess

    import torch

    assert torch.cuda.is_available(), "A CUDA T4 is required; CPU inference is not this experiment."
    gpu = torch.cuda.get_device_name(0)
    assert "T4" in gpu, gpu
    expected = {
        "torch": "2.11.0+cu130",
        "transformers": "4.51.3",
        "datasets": "3.5.0",
        "numpy": "2.2.5",
        "Pillow": "11.2.1",
        "tokenizers": "0.21.4",
        "accelerate": "1.6.0",
        "huggingface-hub": "0.30.2",
        "pandas": "2.2.3",
        "nvidia-ml-py": "12.575.51",
    }
    actual = {k: md.version(k) for k in expected}
    assert actual == expected, dict(expected=expected, actual=actual)
    assert sys.version.split()[0] == "3.13.15", ("Python mismatch", sys.version)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return dict(
        packages=actual,
        python=sys.version,
        gpu=gpu,
        driver=driver,
        cuda=torch.version.cuda,
        total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
    )


class BoardSampler:
    """NVML board-wide used memory: sampled peak, not exact instantaneous peak."""

    initialized = False

    def __init__(self):
        import pynvml

        self.nv = pynvml
        if not BoardSampler.initialized:
            pynvml.nvmlInit()
            BoardSampler.initialized = True
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.stop_event = threading.Event()
        self.values = []

    def sample(self):
        self.values.append(int(self.nv.nvmlDeviceGetMemoryInfo(self.h).used))

    def start(self):
        self.sample()

        def loop():
            while not self.stop_event.wait(0.02):
                self.sample()

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        return max(self.values) / 2**30


def run(args, pilot=False):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    session_started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    env = environment()
    examples, routes = inputs()
    by = {e["example_id"]: e for e in examples}
    ps = processors(args.bounded)
    assert (args.out / "preflight.csv").exists(), "Run prepare first."
    for e in examples:
        with Image.open(args.images / e["image"]) as im:
            assert image_hash(im) == e["image_sha256"]
    pf = pd.read_csv(args.out / "preflight.csv").set_index(["example_id", "policy"])
    for p in ps:
        assert (
            read(args.out / "processors.json")[p]["image_processor"]
            == ps[p].image_processor.to_dict()
        )
    policy_names = [f"bounded_{args.bounded}"] if args.bounded else POLICIES
    signature = dict(
        environment=env,
        source_manifest=read(BASE / "source_manifest.json"),
        script_sha256=sha(__file__),
        metric_sha256=sha(Path(__file__).with_name("metrics.py")),
        model=MODEL,
        revision=REV,
        dataset_revision=DREV,
        policies=policy_names,
        repeats=3,
        prompt_suffix=SUFFIX,
        seed=42,
        attention="eager",
        dtype="float16",
        max_new_tokens=64,
        decoding="greedy",
        board_sampling_ms=20,
        bounded=args.bounded,
        preflight_sha256=sha(args.out / "preflight.csv"),
    )
    eid = digest(signature)
    cfg = args.out / ("config_bounded.json" if args.bounded else "config.json")
    if cfg.exists():
        assert read(cfg) == signature, "Resume configuration changed. Use a separate output folder."
    else:
        save(cfg, signature)
    tag = f"bounded_{args.bounded}" if args.bounded else "native"
    gate = args.out / f"sanity_{tag}.json"
    if not pilot:
        assert (
            gate.exists()
            and read(gate).get("status") == "passed"
            and read(gate)["experiment"] == eid
        ), "GPU sanity gate has not passed."
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REV,
        torch_dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="eager",
    ).eval()
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert all(p.dtype == torch.float16 for p in model.parameters() if p.is_floating_point())
    assert (
        model.config.vision_config.patch_size,
        model.config.vision_config.spatial_merge_size,
    ) == (14, 2)
    save(
        args.out / f"model_runtime_{tag}.json",
        dict(
            model_config=model.config.to_dict(),
            generation_config=model.generation_config.to_dict(),
            generate_overrides=dict(
                do_sample=False, num_beams=1, max_new_tokens=64, use_cache=True
            ),
        ),
    )
    folds = {}
    for f in range(5):
        with np.load(SRC / f"question_image-fold{f}.npz", allow_pickle=False) as z:
            folds[f] = {k: z[k] for k in z.files}

    def choose(e):
        m = folds[int(routes.loc[e["example_id"], "fold"])]
        with Image.open(args.images / e["image"]) as im:
            v = extract_features(im, e["question"])
        gain = (v[m["columns"]] - m["mean"]) / m["scale"] @ m["coef"] + m["intercept"]
        b = 512 if gain > m["threshold"] else 256
        assert b == int(routes.loc[e["example_id"], "question_image_budget"])
        return "cap" + str(b)

    def measure(e, name):
        torch.cuda.synchronize()
        sampler = BoardSampler()
        sampler.start()
        torch.cuda.reset_peak_memory_stats()
        hook = None
        try:
            t0 = time.perf_counter()
            chosen = choose(e) if name == "adaptive_oof" else name
            routing_s = time.perf_counter() - t0 if name == "adaptive_oof" else 0.0
            # Sufficient infeasibility check only: one FP16 full-attention score tensor.
            # No claim that passing this lower bound guarantees feasibility.
            patches = int(pf.loc[(e["example_id"], chosen), "raw_patches"])
            heads = model.config.vision_config.num_heads
            lower_bound = heads * patches * patches * 2
            free, total = torch.cuda.mem_get_info()
            if lower_bound > free:
                save(
                    args.out / f"guard_{tag}.json",
                    dict(
                        status="not_attempted_memory_guard",
                        example_id=e["example_id"],
                        policy=name,
                        raw_patches=patches,
                        one_attention_tensor_lower_bound_bytes=lower_bound,
                        free_bytes=free,
                        total_bytes=total,
                        note="Not an observed OOM. Native resolution unchanged.",
                    ),
                )
                raise RuntimeError(
                    "Native memory lower bound exceeds free VRAM; see guard report. No resolution fallback."
                )
            p = ps[chosen]
            with Image.open(args.images / e["image"]) as im:
                x, info = encode(p, im.convert("RGB"), e["question"])
            preprocessing_s = time.perf_counter() - t0 - routing_s
            expected = pf.loc[(e["example_id"], chosen)]
            assert (
                info["visual_tokens"] == int(expected.visual_tokens)
                and info["prompt_sha256"] == expected.prompt_sha256
            )
            transfer_start = time.perf_counter()
            batch = x.to("cuda")
            torch.cuda.synchronize()
            transfer_s = time.perf_counter() - transfer_start
            base = torch.cuda.memory_allocated()
            counts = []
            hook = model.visual.merger.register_forward_hook(
                lambda module, a, o: counts.append(int(o.shape[0]))
            )
            start = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    **batch, do_sample=False, num_beams=1, max_new_tokens=64, use_cache=True
                )
            torch.cuda.synchronize()
            generation_s = time.perf_counter() - start
            assert counts == [info["visual_tokens"]]
            new = out[0, batch["input_ids"].shape[1] :].cpu().tolist()
            prediction = p.decode(new, skip_special_tokens=True)
            elapsed = time.perf_counter() - t0
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos or []
            result = dict(
                **info,
                chosen_processor=chosen,
                prediction=prediction,
                correct=exact_score(e["label"], prediction),
                generated_tokens=len(new),
                hit_token_limit=len(new) == 64 and (not new or new[-1] not in eos),
                merger_tokens=counts[0],
                routing_s=routing_s,
                preprocess_s=preprocessing_s,
                transfer_s=transfer_s,
                generation_s=generation_s,
                e2e_s=elapsed,
                baseline_allocated_gib=base / 2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            del batch, x, out
        finally:
            if hook is not None:
                hook.remove()
            board = sampler.stop()
        result["sampled_peak_board_gib"] = board
        return result

    ids = read(args.out / "sanity_ids.json") if pilot else list(by)
    # Test high native image/input lengths first; no answer-based pilot selection.
    if pilot:
        ids = sorted(
            ids, key=lambda i: int(pf.loc[(i, policy_names[0]), "input_tokens"]), reverse=True
        )
    else:
        random.Random(42).shuffle(ids)
    records = args.out / ("pilot_records" if pilot else "records")
    records.mkdir(exist_ok=True)
    hist = historical()["cap512"].set_index("example_id") if pilot and not args.bounded else None
    disagreements = []
    try:
        for name in policy_names:
            # Two discarded warmups per policy, matching Phase3 warmup count.
            for _ in range(2):
                measure(by[ids[0]], name)
        for i, qid in enumerate(ids):
            e = by[qid]
            order = policy_names.copy()
            random.Random(qid + "42").shuffle(order)
            for name in order:
                path = records / f"{qid}--{name}.json"
                r = dict(
                    experiment=eid,
                    example_id=qid,
                    image_sha256=e["image_sha256"],
                    policy=name,
                    measurements=[],
                )
                if path.exists():
                    envelope = read(path)
                    r = envelope["record"]
                    assert digest(r) == envelope["sha256"]
                    assert r["experiment"] == eid and r["image_sha256"] == e["image_sha256"]
                    assert (
                        r["example_id"] == qid
                        and r["policy"] == name
                        and 0 <= len(r["measurements"]) <= 3
                    )
                while len(r["measurements"]) < 3:
                    m = measure(e, name)
                    m["session_started"] = session_started
                    r["measurements"].append(m)
                    save(path, dict(record=r, sha256=digest(r)))
                if (
                    hist is not None
                    and name == "cap512"
                    and r["measurements"][0]["prediction"] != hist.loc[qid, "prediction"]
                ):
                    disagreements.append(qid)
            if i % 20 == 0:
                print("pilot" if pilot else "full", i + 1, "/", len(ids), flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        save(
            args.out / f"failure_{tag}.json",
            dict(
                status="observed_cuda_oom",
                experiment=eid,
                example_id=locals().get("qid", ids[0]),
                policy=locals().get("name"),
                error=str(exc),
                total_vram=env["total_vram_bytes"],
                completed_files=len(list(records.glob("*.json"))),
            ),
        )
        if pilot:
            save(gate, dict(status="failed_oom", experiment=eid))
        raise SystemExit(
            "Observed CUDA OOM. Native resolution was NOT reduced; no full-cohort accuracy may be reported."
        )
    if pilot:
        save(
            gate,
            dict(
                status="passed" if not disagreements else "failed_prediction_drift",
                experiment=eid,
                questions=len(ids),
                cap512_prediction_mismatches=disagreements,
                note="Passing finite pilot is not a guarantee against later OOM.",
            ),
        )
        assert not disagreements, (
            "Historical cap512 predictions drifted; investigate before full run."
        )
    else:
        save(
            args.out / f"completion_{tag}.json",
            dict(status="complete", experiment=eid, questions=5009, policies=policy_names),
        )


def weighted_quantile(v, w, q):
    order = np.argsort(v)
    v = np.asarray(v)[order]
    w = np.asarray(w)[order]
    return float(v[np.searchsorted(np.cumsum(w), q * w.sum(), side="left")])


def bootstrap_delta(a, b, seed=342, n=10000):
    # Aligned image means, equal probability for each image; OOF fits held fixed.
    assert a.shape == b.shape and a.ndim == 1
    rng = np.random.default_rng(seed)
    d = a - b
    values = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return dict(
        delta=float(d.mean()),
        ci95=np.quantile(values, [0.025, 0.975]).tolist(),
        ci98_333=np.quantile(values, [0.05 / 6, 1 - 0.05 / 6]).tolist(),
    )


def analyze(args):
    examples, _ = inputs()
    by = {e["example_id"]: e for e in examples}
    args.out.mkdir(parents=True, exist_ok=True)
    historical_vectors = historical()
    frames = {}
    measurements = {}
    coverage = []
    for name in POLICIES + ([f"bounded_{args.bounded}"] if args.bounded else []):
        rows = []
        allms = []
        for p in sorted((args.out / "records").glob(f"*--{name}.json")):
            env = read(p)
            r = env["record"]
            assert digest(r) == env["sha256"]
            assert r["policy"] == name
            cfg = read(
                args.out / ("config_bounded.json" if name.startswith("bounded_") else "config.json")
            )
            assert r["experiment"] == digest(cfg)
            e = by[r["example_id"]]
            assert e["image_sha256"] == r["image_sha256"]
            ms = r["measurements"]
            if len(ms) != 3:
                continue
            for m in ms:
                assert m["correct"] == exact_score(e["label"], m["prediction"])
                assert m["visual_tokens"] == m["merger_tokens"] and m["e2e_s"] > 0
                allms.append(dict(example_id=e["example_id"], image_sha256=e["image_sha256"], **m))
            rows.append(
                dict(
                    example_id=e["example_id"],
                    image_sha256=e["image_sha256"],
                    source_split=e["source_split"],
                    correct=ms[0]["correct"],
                    visual_tokens=ms[0]["visual_tokens"],
                    latency=np.mean([m["e2e_s"] for m in ms]),
                    stable=len({m["prediction"] for m in ms}) == 1,
                    truncated=any(m["hit_token_limit"] for m in ms),
                )
            )
        coverage.append(dict(policy=name, completed_questions=len(rows), expected_questions=5009))
        if len(rows) == 5009:
            f = pd.DataFrame(rows)
            assert f.example_id.nunique() == 5009
            frames[name] = f
            measurements[name] = pd.DataFrame(allms)
        elif rows:
            pd.DataFrame(rows).to_csv(args.out / f"partial_{name}.csv", index=False)
    pd.DataFrame(coverage).to_csv(args.out / "coverage.csv", index=False)
    summary = []
    vectors = {}
    for name, f in frames.items():
        g = f.groupby("image_sha256")[["correct", "visual_tokens", "latency"]].mean().sort_index()
        vectors[name] = g
        m = measurements[name]
        counts = m.groupby("image_sha256").example_id.transform("count")
        w = 1 / counts
        summary.append(
            dict(
                policy=name,
                accuracy=g.correct.mean(),
                accuracy_per_question=f.correct.mean(),
                tokens_mean=g.visual_tokens.mean(),
                e2e_mean_s=g.latency.mean(),
                e2e_p50_s=weighted_quantile(m.e2e_s, w, 0.5),
                e2e_p95_s=weighted_quantile(m.e2e_s, w, 0.95),
                peak_allocated_gib=m.peak_allocated_gib.max(),
                sampled_peak_board_gib=m.sampled_peak_board_gib.max(),
                unstable_questions=int((~f.stable).sum()),
                truncated_questions=int(f.truncated.sum()),
                provenance="fresh_T4",
            )
        )
    # Historical performance remains separate from fresh service latency.
    for name, f in historical_vectors.items():
        g = f.groupby("image_sha256")[["correct", "visual_tokens", "latency"]].mean().sort_index()
        vectors["historical_" + name] = g
    comparisons = []
    for target in ["native_default"] + ([f"bounded_{args.bounded}"] if args.bounded else []):
        if target not in frames:
            continue
        for ref in [
            "cap1024",
            "cap512",
            "adaptive_oof",
            "historical_cap1024",
            "historical_cap512",
            "historical_adaptive_oof",
        ]:
            if ref not in vectors:
                continue
            a, b = vectors[target], vectors[ref]
            assert a.index.equals(b.index)
            row = dict(
                target=target,
                reference=ref,
                **bootstrap_delta(a.correct.to_numpy(), b.correct.to_numpy()),
            )
            row["tokens_delta"] = bootstrap_delta(
                a.visual_tokens.to_numpy(), b.visual_tokens.to_numpy()
            )
            row["tokens_saved_by_reference"] = 1 - float(
                b.visual_tokens.mean() / a.visual_tokens.mean()
            )
            if not ref.startswith("historical_"):
                row["e2e_delta"] = bootstrap_delta(a.latency.to_numpy(), b.latency.to_numpy())
            comparisons.append(row)
        # Sensitivity excludes the previously studied 191 validation images.
        train = set(e["image_sha256"] for e in examples if e["source_split"] == "train")
        save(
            args.out / f"{target}_train_only.json",
            {
                n: dict(
                    accuracy=float(g.loc[g.index.isin(train), "correct"].mean()),
                    tokens=float(g.loc[g.index.isin(train), "visual_tokens"].mean()),
                )
                for n, g in vectors.items()
            },
        )
    # Expected random routing, matched in REAL mean tokens, without answer-based tuning.
    if all(k in vectors for k in ["cap256", "cap512", "adaptive_oof"]):
        lo, hi, ad = [vectors[k] for k in ["cap256", "cap512", "adaptive_oof"]]
        p = float(
            (ad.visual_tokens.mean() - lo.visual_tokens.mean())
            / (hi.visual_tokens.mean() - lo.visual_tokens.mean())
        )
        assert 0 <= p <= 1
        expected = (1 - p) * lo + p * hi
        assert np.isclose(expected.visual_tokens.mean(), ad.visual_tokens.mean())
        save(
            args.out / "random_matched.json",
            dict(
                probability_512=p,
                accuracy=float(expected.correct.mean()),
                tokens=float(expected.visual_tokens.mean()),
                comparison=bootstrap_delta(ad.correct.to_numpy(), expected.correct.to_numpy()),
                interpretation="Expected policy, not a realized random run. Matching p held fixed in conditional bootstrap. No latency-cost matching claim.",
            ),
        )
    save(args.out / "comparisons.json", comparisons)
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    save(
        args.out / "status.json",
        dict(
            status="complete"
            if "native_default" in frames
            else "results pending GPU run or incomplete",
            native_complete="native_default" in frames,
            weighting="equal image",
            metric="format_normalized_exact_v1",
            bootstrap="10000 paired image resamples conditional on frozen OOF fits; marginal 95% and Bonferroni family 95% for three references",
            board_memory="20ms sampled board-wide maximum, not an exact peak",
            test_accessed=False,
        ),
    )
    plot(args.out, summary, historical_vectors)


def plot(out, summary, hist):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    points = []
    for name, f in hist.items():
        g = f.groupby("image_sha256")[["correct", "visual_tokens"]].mean()
        x, y = g.visual_tokens.mean(), 100 * g.correct.mean()
        ax.scatter(x, y, marker="o", facecolors="none", edgecolors="gray")
        ax.annotate(
            "historical " + name, (x, y), xytext=(4, -13), textcoords="offset points", fontsize=8
        )
    for r in summary:
        x, y = r["tokens_mean"], 100 * r["accuracy"]
        points.append((x, y, r["policy"]))
        ax.scatter(x, y, marker="*" if r["policy"] == "native_default" else "s", s=110)
        ax.annotate(r["policy"], (x, y), xytext=(4, 6), textcoords="offset points", fontsize=8)
    front = sorted(
        (x, y)
        for x, y, n in points
        if not any(a <= x and b >= y and (a < x or b > y) for a, b, _ in points)
    )
    if front:
        ax.plot(*zip(*front), ls="--", alpha=0.4)
    if not any(r["policy"] == "native_default" for r in summary):
        ax.text(
            0.04,
            0.96,
            "Native default: RESULTS PENDING GPU RUN\nNo native point has been estimated.",
            transform=ax.transAxes,
            va="top",
            bbox=dict(facecolor="white", edgecolor="gray"),
        )
    ax.set(
        xlabel="Mean actual visual tokens (equal image weight)",
        ylabel="Format-normalized exact accuracy (%)",
        title="ChartQA development cohort: 5000 images / 5009 questions",
    )
    ax.margins(x=0.22, y=0.12)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=180)
    fig.savefig(out / "pareto.svg")
    plt.close(fig)


def main():
    global BASE, SRC
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "prepare", "sanity", "run", "analyze"])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE,
        help="Historical bundle, including source_manifest.json and sources/.",
    )
    parser.add_argument("--out", type=Path, default=Path("results/native_default"))
    parser.add_argument("--images", type=Path, default=Path("data/native_default_images"))
    parser.add_argument(
        "--bounded",
        type=int,
        default=None,
        help="Distinct bounded-high-resolution comparator, e.g. 2048; never replaces native default.",
    )
    args = parser.parse_args()
    BASE = args.data_dir
    SRC = BASE / "sources"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        audit(args.out)
    elif args.stage == "prepare":
        prepare(args)
    elif args.stage == "sanity":
        run(args, pilot=True)
    elif args.stage == "run":
        run(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
