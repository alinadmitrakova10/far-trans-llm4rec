"""Frozen HW8/HW9 encoding routines from 13cdcd6a01c4eb5f8afd2565d8098614ea7c6d13."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()



MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_FILES = {
    "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
}
QWEN = {"model": MODEL, "revision": REVISION, "device": "cpu", "dtype": "float32",
        "attention_implementation": "sdpa", "padding_side": "left", "batch_size": 16,
        "max_input_tokens": 128, "torch_threads": 4, "pooling": "last non-padding token",
        "cache": False, "prompt": None, "generation": None, "finetuning": False,
        "add_special_tokens": True, "truncation": False, "deduplicate_identical_texts": True}


def tfidf_vectors(texts, details):
    from sklearn.feature_extraction.text import TfidfVectorizer

    start = perf_counter()
    vectorizer = TfidfVectorizer(analyzer=str.splitlines, norm=None, smooth_idf=True,
                                 sublinear_tf=False, dtype=np.float64)
    matrix = vectorizer.fit_transform(texts).toarray()
    details["fit_transform_seconds"] = perf_counter() - start
    return matrix


def qwen_vectors(texts, details, args):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(QWEN["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    model_dir = args.model_dir
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES),
                                           local_files_only=not args.allow_download, token=False))
    details["resolve_files_seconds"] = perf_counter() - start
    start = perf_counter()
    hashes = {name: file_hash(model_dir / name) for name in MODEL_FILES}
    if hashes != MODEL_FILES:
        raise ValueError("Model file SHA256 does not match the pinned Qwen revision")
    details["model_files_sha256"] = hashes
    details["verify_model_files_seconds"] = perf_counter() - start

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left", use_fast=True,
                                              local_files_only=True, trust_remote_code=False)
    model, loading_info = AutoModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="sdpa", use_safetensors=True,
        local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading_info.get(key):
            raise ValueError(f"Model weights failed to load cleanly: {key}: {loading_info[key]}")
    model.eval().requires_grad_(False)
    details.update({"load_model_and_tokenizer_seconds": perf_counter() - start,
                    "unexpected_checkpoint_keys": loading_info.get("unexpected_keys", []),
                    "loaded_model_class": type(model).__name__, "loaded_dtype": str(model.dtype),
                    "loaded_device": str(model.device), "tokenizer_class": type(tokenizer).__name__,
                    "pad_token_id": tokenizer.pad_token_id, "torch_interop_threads": 1,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()})

    distinct = list(dict.fromkeys(texts))
    indices = {text: index for index, text in enumerate(distinct)}
    vectors, lengths = [], []
    tokenize_seconds = forward_seconds = 0.0
    batch_size = QWEN["batch_size"]
    with torch.inference_mode():
        for offset in range(0, len(distinct), batch_size):
            start = perf_counter()
            batch = tokenizer(distinct[offset:offset + batch_size], padding=True, truncation=False,
                              add_special_tokens=True, return_tensors="pt")
            lengths.extend(batch["attention_mask"].sum(dim=1).tolist())
            if batch["input_ids"].shape[1] > QWEN["max_input_tokens"]:
                raise ValueError("Asset text exceeds input limit. No input is silently truncated.")
            if not bool(batch["attention_mask"][:, -1].all()):
                raise ValueError("Expected left padding and a real final token")
            tokenize_seconds += perf_counter() - start

            start = perf_counter()
            hidden = model(**batch, use_cache=False).last_hidden_state
            vectors.append(hidden[:, -1, :].contiguous().numpy())
            forward_seconds += perf_counter() - start
            print(f"qwen {len(lengths)}/{len(distinct)} unique descriptions", flush=True)

    details.update({"distinct_texts_encoded": len(distinct), "input_tokens_min": min(lengths),
                    "input_tokens_max": max(lengths), "tokenization_seconds": tokenize_seconds,
                    "forward_and_pool_seconds": forward_seconds})
    return np.concatenate(vectors)[[indices[text] for text in texts]]
