import argparse
import copy
import json
import time
from pathlib import Path

import torch

from cipher_decryption import common
from cipher_decryption import data, metrics
from cipher_decryption import model as model_module


def move_batch(batch, device):
    moved_batch = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved_batch[key] = value.to(device)
        else:
            moved_batch[key] = value
    return moved_batch


def load_model_for_inference(config, model_name, use_huggingface, device):
    if model_name not in ["transformer", "mamba", "deltanet", "hybrid"]:
        raise NotImplementedError(f"Unknown model: {model_name}")
    if use_huggingface:
        remote = config["inference"]["huggingface"][model_name]
        path = common.download_checkpoint(
            remote["repo_id"], remote["filename"], remote["revision"]
        )
    else:
        path = Path(config["training"]["checkpoint_directory"]) / model_name / "best.pt"
    checkpoint = common.load_checkpoint(path, device)
    saved_config = copy.deepcopy(checkpoint["config"])
    if saved_config.get("model") != model_name:
        raise ValueError("The checkpoint model does not match the requested model")
    vocabulary = checkpoint["vocabulary"]
    model = model_module.build_model(saved_config, vocabulary).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for key in [model_name, "tokenization"]:
        if key in saved_config:
            config[key] = saved_config[key]
    config["model"] = model_name
    model.eval()
    return model, vocabulary


def inference_loader_config(config):
    inference_settings = config.get("inference", {})
    batching_overrides = {}
    for name in ("batch_size", "token_budget"):
        if inference_settings.get(name) is not None:
            batching_overrides[name] = inference_settings[name]
    if not batching_overrides:
        return config
    adjusted_config = copy.deepcopy(config)
    adjusted_config[adjusted_config.get("model", "transformer")]["training"].update(
        batching_overrides
    )
    return adjusted_config


def write_predictions(path, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            record = {"id": prediction["id"], "text": prediction["text"]}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def decrypt_examples(model, examples, vocabulary, config, device):
    raw_examples = []
    for row in examples:
        raw_examples.append({"id": row["id"], "ciphertext": row["ciphertext"]})
    loader = data.make_positional_loader(
        raw_examples, vocabulary, inference_loader_config(config), shuffle=False
    )
    assembled = {}
    for row in examples:
        assembled[row["id"]] = []
    offsets = {}
    for row in examples:
        offsets[row["id"]] = 0
    was_training = model.training
    model.eval()
    amp = (
        config[config["model"]]["training"]
        .get("mixed_precision", {})
        .get("enabled_on_cuda", False)
    )
    try:
        with torch.inference_mode():
            for batch in loader:
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda" and amp,
                ):
                    logits = model(move_batch(batch, device))
                if logits.size(-1) <= 4:
                    raise ValueError(
                        "The target vocabulary has no plaintext characters"
                    )
                character_count = logits.size(-1) - 4
                character_logits = logits[:, :, 4:]
                blank_logits = logits[
                    :, :, vocabulary["blank_id"] : vocabulary["blank_id"] + 1
                ]
                candidates = torch.cat((character_logits, blank_logits), dim=-1)
                selected = candidates.argmax(-1)
                tokens = torch.where(
                    selected == character_count, vocabulary["blank_id"], selected + 4
                ).tolist()
                for identifier, row_tokens, start, end, context in zip(
                    batch["ids"],
                    tokens,
                    batch["start"],
                    batch["end"],
                    batch["context_length"],
                ):
                    assembled[identifier].append(
                        (start, row_tokens[context : context + end - start])
                    )
    finally:
        model.train(was_training)
    predictions = []
    for example, source in zip(examples, loader.dataset.sources):
        identifier = example["id"]
        output = []
        for start, tokens in sorted(assembled[identifier]):
            if start != offsets[identifier]:
                raise RuntimeError(
                    f"Noncontiguous prediction chunks for {identifier!r}"
                )
            output.extend(tokens)
            offsets[identifier] += len(tokens)
        if len(output) != len(source):
            raise RuntimeError(f"Incomplete position coverage for {identifier!r}")
        emitted = []
        for token in output:
            if token != vocabulary["blank_id"]:
                emitted.append(token)
        record = {
            "id": identifier,
            "text": data.decode_tokens(emitted, vocabulary["target"]),
        }
        if config.get("inference", {}).get("return_generation_status", False):
            record["generation_complete"] = True
        predictions.append(record)
    return predictions


def run_inference(
    config_path,
    model_name,
    split,
    input_path=None,
    use_huggingface=True,
    evaluate=False,
    output_directory=None,
):
    common.load_environment()
    config = common.load_config(config_path)
    use_huggingface = use_huggingface and config["inference"].get("use_huggingface", True)
    model_name = model_name or config["model"]
    config["model"] = model_name
    device = torch.device(
        config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, vocabulary = load_model_for_inference(
        config, model_name, use_huggingface, device
    )
    if input_path:
        examples = data.load_inputs(
            input_path, config["data"]["id_key"], config["data"]["cipher_text_key"]
        )
        filename = "decrypted.jsonl"
    else:
        examples = data.load_examples(config, split)
        filename = config["inference"]["split_filename"].format(split=split)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    predictions = decrypt_examples(model, examples, vocabulary, config, device)
    peak_vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    maximum_vram = config["inference"].get("max_vram_gb")
    if maximum_vram is not None and peak_vram > maximum_vram * 1024**3:
        raise RuntimeError(
            f"Inference allocated {peak_vram / 1024 ** 3:.3f} GiB, exceeding the {maximum_vram} GiB limit"
        )
    seconds = time.perf_counter() - started
    path = Path(output_directory or config["inference"]["output_directory"]) / filename
    write_predictions(path, predictions)
    print(
        f"Wrote {len(predictions)} predictions to {path}; seconds={seconds:.2f}, peak_vram_bytes={peak_vram}",
        flush=True,
    )
    if evaluate and not input_path:
        save_split_metrics(
            config, model_name, split, predictions, examples, seconds, peak_vram
        )
    return path


def save_split_metrics(
    config, model_name, split, predictions, examples, seconds, peak_vram
):
    scores = metrics.evaluate_text(
        [record["text"] for record in predictions],
        [example["text"] for example in examples],
        config["metrics"],
    )
    report = {
        "model": model_name,
        "split": split,
        "examples": len(examples),
        "inference_seconds": seconds,
        "peak_vram_bytes": peak_vram,
        **scores,
    }
    path = Path(config["tracking"]["results_directory"]) / f"{model_name}_{split}_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Decrypt examples with a trained checkpoint."
    )
    parser.add_argument("--config")
    parser.add_argument(
        "--model", choices=["transformer", "mamba", "deltanet", "hybrid"]
    )
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="test"
    )
    parser.add_argument("--input", help="JSONL file or folder with only ciphertext")
    parser.add_argument("--local", action="store_true", help="use a local checkpoint")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--output-directory")
    args = parser.parse_args()
    run_inference(
        args.config or f"configs/{args.model or 'hybrid'}.yaml",
        args.model,
        args.split,
        args.input,
        not args.local,
        args.evaluate,
        args.output_directory,
    )


if __name__ == "__main__":
    main()
