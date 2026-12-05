"""Score a MarketSense pending export on Colab T4, or benchmark locally without downloads.

This file is standalone so Colab can run it with only the exported batch.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

MODEL_NAME = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
MAX_LENGTH = 512
VARIANTS = {"hl": "text_headline", "hl_lead": "text_headline_lead"}
SCORES = {"pos": "positive", "neg": "negative", "neu": "neutral"}


def peak_rss_mib():
    if sys.platform != "win32":
        import resource
        unit = 2**20 if sys.platform == "darwin" else 2**10
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit

    from ctypes import POINTER, Structure, WinDLL, byref, c_size_t, sizeof
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class ProcessMemoryCounters(Structure):
        _fields_ = [("size", DWORD), ("faults", DWORD), ("peak_working_set", c_size_t),
                    ("working_set", c_size_t), ("pools", c_size_t * 4),
                    ("pagefile", c_size_t), ("peak_pagefile", c_size_t)]

    counters = ProcessMemoryCounters()
    counters.size = sizeof(counters)
    current_process = WinDLL("kernel32").GetCurrentProcess
    current_process.restype = HANDLE
    read_memory = WinDLL("psapi").GetProcessMemoryInfo
    read_memory.argtypes = [HANDLE, POINTER(ProcessMemoryCounters), DWORD]
    read_memory.restype = BOOL
    if not read_memory(current_process(), byref(counters), counters.size):
        raise OSError("Could not measure benchmark memory.")
    return counters.peak_working_set / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, help="Required for GPU scoring.")
    parser.add_argument("--cpu-benchmark", action="store_true", help="Use a cached checkpoint, sample at most 16 articles, write no scores.")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    width = args.batch_size or (4 if args.cpu_benchmark else 32)
    if width < 1 or (args.cpu_benchmark and width > 16):
        parser.error("Invalid batch size.")
    if not args.cpu_benchmark and (args.output is None or args.output.exists()):
        parser.error("Supply a new --output file for GPU scoring.")

    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    frame = pd.read_parquet(args.input)
    if frame.empty or frame.news_id.isna().any() or not frame.news_id.is_unique:
        raise ValueError("Expected a nonempty pending export with unique IDs.")
    if args.cpu_benchmark:
        memory_before = peak_rss_mib()
        torch.set_num_threads(min(torch.get_num_threads(), 2))
        # Cover short and long cleaned leads without requiring a large batch.
        ordered = frame.assign(length=frame.text_headline_lead.str.len()).sort_values("length")
        count = min(len(ordered), 16)
        positions = [i * (len(ordered) - 1) // (count - 1) for i in range(count)] if count > 1 else [0]
        frame = ordered.iloc[positions].drop(columns="length").copy()
    elif not torch.cuda.is_available():
        parser.error("Use the Colab T4 GPU runtime. Full local CPU scoring is disabled.")

    device = "cpu" if args.cpu_benchmark else "cuda"
    started = perf_counter()
    options = dict(revision=REVISION, local_files_only=args.cpu_benchmark)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **options)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, **options).to(device).eval()
    label_ids = {str(label).lower(): int(i) for i, label in model.config.id2label.items()}
    if set(label_ids) != set(SCORES.values()):
        raise ValueError("Unexpected checkpoint label mapping.")
    inference_start = perf_counter()
    with torch.inference_mode():
        for prefix, column in VARIANTS.items():
            results = []
            texts = frame[column].tolist()
            for offset in range(0, len(texts), width):
                tokens = tokenizer(texts[offset:offset + width], padding=True, truncation=True,
                                   max_length=MAX_LENGTH, return_tensors="pt").to(device)
                results.extend(model(**tokens).logits.softmax(dim=-1).cpu().tolist())
            for suffix, label in SCORES.items():
                frame[f"{prefix}_{suffix}"] = [row[label_ids[label]] for row in results]
            frame[f"{prefix}_net_sentiment"] = frame[f"{prefix}_pos"] - frame[f"{prefix}_neg"]
    elapsed = perf_counter() - inference_start
    if args.cpu_benchmark:
        print(json.dumps(dict(articles=len(frame), variants=2, load_seconds=inference_start - started,
                              inference_seconds=elapsed, articles_per_second=len(frame) / elapsed,
                              baseline_peak_rss_mib=memory_before, peak_rss_mib=peak_rss_mib())))
        return

    with args.input.open("rb") as stream:
        input_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = frame.assign(model_name=MODEL_NAME, model_revision=REVISION, max_length=MAX_LENGTH,
                         input_sha256=input_sha256)
    with args.output.open("xb") as stream:
        frame.to_parquet(stream, index=False)
    print(json.dumps(dict(scored_articles=len(frame), variants=2, device=torch.cuda.get_device_name(),
                          inference_seconds=elapsed, articles_per_second=len(frame) / elapsed)))


if __name__ == "__main__":
    main()
