import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from cipher_decryption import common
from cipher_decryption import data, distributed, metrics
from cipher_decryption import model as model_module
from cipher_decryption.early_stopping import ValidationEarlyStopping
from cipher_decryption.infer import decrypt_examples, move_batch, write_predictions


class TrainingTimeLimit(Exception):
    def __init__(self, progress):
        super().__init__("The training time budget has been reached")
        self.progress = progress


class TrainingStepLimit(Exception):
    def __init__(self, progress):
        super().__init__("The optimizer update budget has been reached")
        self.progress = progress


class TrainingEarlyStop(Exception):
    def __init__(self, progress):
        super().__init__("Validation loss stopped improving")
        self.progress = progress


def learning_rate_multiplier(step, total_steps, training_config):
    warmup = training_config.get("warmup", {})
    warmup_steps = round(total_steps * warmup.get("fraction_of_total_steps", 0.1))
    warmup_steps = max(warmup.get("minimum_steps", 50), warmup_steps)
    warmup_steps = min(
        warmup.get("maximum_steps", 500), warmup_steps, max(1, total_steps - 1)
    )
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps + 1) / max(1, total_steps - warmup_steps))
    minimum = training_config.get("minimum_learning_rate_multiplier", 0.1)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def split_batch(batch, start, end):
    sliced_batch = {}
    for key, value in batch.items():
        if torch.is_tensor(value) or isinstance(value, list):
            sliced_batch[key] = value[start:end]
        else:
            sliced_batch[key] = value
    return sliced_batch


def mixed_precision_enabled(training_config, device):
    return device.type == "cuda" and training_config.get("mixed_precision", {}).get(
        "enabled_on_cuda", True
    )


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    pad_id,
    training_config=None,
    scaler=None,
    scheduler=None,
    on_step=None,
    skip_examples=0,
    initial_progress=None,
):
    training_config = training_config or {}
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return distributed.train_epoch(
            model,
            loader,
            optimizer,
            device,
            pad_id,
            training_config,
            scaler,
            scheduler,
            on_step,
            skip_examples,
            initial_progress,
        )
    effective_batch_size = training_config.get("batch_size", 64)
    if not isinstance(effective_batch_size, int) or effective_batch_size < 1:
        raise ValueError("training.batch_size must be a positive integer")
    amp_enabled = mixed_precision_enabled(training_config, device)
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    initial_progress = initial_progress or {}
    total_loss = initial_progress.get("loss_sum", 0.0)
    total_tokens = initial_progress.get("tokens", 0)
    total_examples = initial_progress.get("examples", 0)
    if total_examples != skip_examples:
        raise ValueError(
            "Resume progress must account for exactly the skipped examples"
        )
    remaining_skip = skip_examples
    accumulated_tokens = 0
    accumulated_examples = 0
    accumulated_loss = 0.0
    optimizer_steps = initial_progress.get("optimizer_steps", 0)
    skipped_steps = initial_progress.get("skipped_optimizer_steps", 0)
    previous_seconds = initial_progress.get("seconds", 0.0)
    started = time.perf_counter()

    def update():
        nonlocal accumulated_tokens, accumulated_examples, accumulated_loss, optimizer_steps, skipped_steps
        if not accumulated_tokens:
            raise ValueError("A training accumulation group contains no target tokens")
        scaler.unscale_(optimizer)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(effective_batch_size / accumulated_tokens)
        gradient_clip = training_config.get("gradient_clip", 1.0)
        gradient_norm = None
        if gradient_clip is not None:
            gradient_norm = float(
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            )
        learning_rate = optimizer.param_groups[0]["lr"]
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < previous_scale
        if skipped:
            skipped_steps += 1
        else:
            optimizer_steps += 1
            if scheduler is not None:
                scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if on_step is not None:
            on_step(
                {
                    "train/update_loss": accumulated_loss / accumulated_tokens,
                    "train/update_tokens": accumulated_tokens,
                    "train/update_examples": accumulated_examples,
                    "train/gradient_norm": gradient_norm,
                    "train/learning_rate": learning_rate,
                    "train/skipped_update": int(skipped),
                    "processed_examples": total_examples,
                    "epoch_progress": {
                        "loss_sum": total_loss,
                        "tokens": total_tokens,
                        "examples": total_examples,
                        "optimizer_steps": optimizer_steps,
                        "skipped_optimizer_steps": skipped_steps,
                        "seconds": previous_seconds + time.perf_counter() - started,
                    },
                }
            )
        accumulated_tokens = 0
        accumulated_examples = 0
        accumulated_loss = 0.0

    for batch in loader:
        batch_size = batch["target_output"].size(0)
        start = min(remaining_skip, batch_size)
        remaining_skip -= start
        while start < batch_size:
            end = min(batch_size, start + effective_batch_size - accumulated_examples)
            microbatch = move_batch(split_batch(batch, start, end), device)
            targets = microbatch["target_output"]
            tokens = int(targets.ne(pad_id).sum().item())
            if not tokens:
                raise ValueError("A training microbatch contains no target tokens")
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                logits = model(microbatch)
                loss_sum = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=pad_id,
                    reduction="sum",
                )
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("The training loss became non-finite")
            scaler.scale(loss_sum / effective_batch_size).backward()
            loss_value = loss_sum.detach().item()
            total_loss += loss_value
            total_tokens += tokens
            total_examples += end - start
            accumulated_loss += loss_value
            accumulated_tokens += tokens
            accumulated_examples += end - start
            start = end
            if accumulated_examples == effective_batch_size:
                update()
    if accumulated_examples:
        update()
    if remaining_skip:
        raise ValueError("The saved example cursor exceeds the current training split")
    if not total_tokens:
        raise ValueError("The training loader is empty")
    return {
        "train_loss": total_loss / total_tokens,
        "tokens": total_tokens,
        "examples": total_examples,
        "optimizer_steps": optimizer_steps,
        "skipped_optimizer_steps": skipped_steps,
        "seconds": previous_seconds + time.perf_counter() - started,
        "loss_sum": total_loss,
    }


def validate(model, loader, vocabulary, config, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    training_config = config.get(config.get("model", "transformer"), {}).get(
        "training", {}
    )
    pad_id = vocabulary["target"]["special_tokens"]["pad"]
    try:
        with torch.inference_mode():
            for batch in loader:
                batch = move_batch(batch, device)
                targets = batch["target_output"]
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=mixed_precision_enabled(training_config, device),
                ):
                    logits = model(batch)
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        ignore_index=pad_id,
                        reduction="sum",
                    )
                total_loss += loss.item()
                total_tokens += int(targets.ne(pad_id).sum().item())
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("The validation loader has no target tokens")
    if not math.isfinite(total_loss):
        raise FloatingPointError("The validation loss became non-finite")
    return {
        "validation_loss": total_loss / total_tokens,
        "validation_tokens": total_tokens,
    }


def select_probe_examples(examples, count, selection):
    def ciphertext_length(example):
        return len(example["ciphertext"])

    by_length = sorted(examples, key=ciphertext_length)
    if selection == "shortest":
        return by_length[:count]
    if selection == "length_stratified":
        probe_size = min(count, len(by_length))
        last_index = len(by_length) - 1
        evenly_spaced_ranks = []
        for rank in range(probe_size):
            evenly_spaced_ranks.append(round(rank * last_index / max(1, probe_size - 1)))
        selected = []
        for rank in evenly_spaced_ranks:
            selected.append(by_length[rank])
        return selected
    raise ValueError("Unknown validation probe selection")


def validation_probe(model, examples, vocabulary, config, device):
    # decrypt a few validation lines of different lengths during training
    training_config = config[config["model"]]["training"]
    count = training_config.get("validation_probe_examples", 16)
    selection = training_config.get("validation_probe_selection", "shortest")
    selected = select_probe_examples(examples, count, selection)
    records = decrypt_examples(model, selected, vocabulary, config, device)
    values = metrics.evaluate_text(
        [row["text"] for row in records],
        [row["text"] for row in selected],
        config.get("metrics", {}),
    )
    values["stratified_examples"] = len(selected)
    return {f"validation_probe/{key}": value for key, value in values.items()}


def validate_with_probe(model, loader, examples, vocabulary, config, device):
    values = validate(model, loader, vocabulary, config, device)
    values.update(validation_probe(model, examples, vocabulary, config, device))
    return values


def score_split(model, examples, split, vocabulary, config, device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    predictions = decrypt_examples(model, examples, vocabulary, config, device)
    split_metrics = metrics.evaluate_text(
        [record["text"] for record in predictions],
        [record["text"] for record in examples],
        config["metrics"],
    )
    split_metrics["inference_seconds"] = time.perf_counter() - started
    split_metrics["peak_vram_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    maximum_vram = config["inference"].get("max_vram_gb")
    if (
        maximum_vram is not None
        and split_metrics["peak_vram_bytes"] > maximum_vram * 1024**3
    ):
        raise RuntimeError(
            f"{split} inference exceeded the configured {maximum_vram} GiB VRAM limit"
        )
    return split_metrics, predictions


def run_training(config_path, model_name=None, resume=None):
    run_started = time.perf_counter()
    common.load_environment()
    config = common.load_config(config_path)
    config["model"] = model_name or config.get("model", "transformer")
    model_name = config["model"]
    if model_name not in ["transformer", "mamba", "deltanet", "hybrid"]:
        raise NotImplementedError(f"Unknown model: {model_name}")
    if model_name not in config:
        raise ValueError(
            f"The configuration has no {model_name} settings; select its matching YAML file"
        )
    training_config = config[model_name]["training"]
    max_steps = training_config.get("max_steps")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise ValueError("training.max_steps must be a positive integer")
    time_limit = config.get("runtime", {}).get("max_training_seconds")
    if time_limit is not None and time_limit <= 0:
        raise ValueError("runtime.max_training_seconds must be positive")
    common.set_seed(training_config.get("seed", config.get("seed", 0)))
    device = torch.device(
        config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = distributed.initialize(device)
    checkpoint_directory = Path(config["training"]["checkpoint_directory"]) / model_name
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_directory / "best.pt"
    last_path = checkpoint_directory / "last.pt"
    if resume:
        state = common.load_checkpoint(last_path if resume == "last" else resume, device)
    else:
        state = None
    if state:
        if state["config"].get("model", "transformer") != model_name:
            raise ValueError(
                "The resume checkpoint model does not match the requested model"
            )
        if state["config"][model_name] != config[model_name]:
            raise ValueError(
                "Resume requires the saved model configuration to match the requested configuration"
            )
        if state.get("optimizer_state_dict") is None:
            raise ValueError(
                "Resume requires last.pt with optimizer state, rather than the public inference checkpoint"
            )
        vocabulary = state["vocabulary"]
    train_examples = data.load_examples(config, "train")
    validation_examples = data.load_examples(config, "validation")
    if not train_examples or not validation_examples:
        raise ValueError("Training and validation splits must both be nonempty")
    data_fingerprints = {
        split: data.fingerprint_examples(examples)
        for split, examples in [
            ("train", train_examples),
            ("validation", validation_examples),
        ]
    }
    batching_policy = {
        "seed": training_config.get("seed", config.get("seed", 0)),
        "batch_size": training_config["batch_size"],
        "token_budget": training_config.get("token_budget"),
    }
    if state:
        required = config.get("runtime", {}).get("require_data_fingerprints", False)
        if required and "data_fingerprints" not in state:
            raise ValueError(
                "Resume checkpoint has no data fingerprints; start a fresh run"
            )
        if state.get("data_fingerprints", data_fingerprints) != data_fingerprints:
            raise ValueError(
                "Resume data fingerprint mismatch; dataset content or order changed"
            )
        if state.get("batching_policy", batching_policy) != batching_policy:
            raise ValueError("Resume requires the saved batching policy and seed")
    if not state:
        def fit_vocabulary():
            return data.build_positional_vocabulary(train_examples, config[model_name])

        vocabulary = distributed.rank_zero_call(fit_vocabulary)
    train_loader = data.make_positional_loader(train_examples, vocabulary, config, shuffle=True)
    validation_loader = data.make_positional_loader(
        validation_examples, vocabulary, config, shuffle=False
    )
    model = model_module.build_model(config, vocabulary).to(device)
    optimizer = common.build_optimizer(model, training_config)
    training_units = len(train_loader.dataset)
    total_steps = max_steps or training_config["epochs"] * math.ceil(
        training_units / training_config["batch_size"]
    )
    if state and state.get("schedule_total_steps", total_steps) != total_steps:
        raise ValueError("Resume requires the saved learning rate schedule horizon")
    def scheduled_rate(step):
        return learning_rate_multiplier(step, total_steps, training_config)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scheduled_rate)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=mixed_precision_enabled(training_config, device)
    )
    start_epoch = 0
    global_step = 0
    best_loss = math.inf
    best_epoch = None
    best_commit = None
    if state:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = state["epoch"] + int(state.get("epoch_complete", True))
        global_step = state["global_step"]
        best_loss = state["best_loss"]
        best_epoch = state.get("best_epoch")
        best_commit = state.get("best_commit")
    stopping_settings = training_config.get("early_stopping", {})
    validation_stopping = ValidationEarlyStopping(
        stopping_settings, state.get("validation_early_stopping") if state else None
    )
    last_validation_step = None
    last_validation = None
    # checkpoints are only uploaded if you set your own repo
    upload_repo = config["training"].get("upload_repo")
    upload_filename = f"{model_name}/checkpoint.pt"
    base_model = model
    model = distributed.wrap(model, device)
    seed = training_config.get("seed", config.get("seed", 0))
    if state:
        distributed.restore_rng(state, device, seed)
    elif distributed.active():
        torch.manual_seed(seed + distributed.rank())
        if device.type == "cuda":
            torch.cuda.manual_seed(seed + distributed.rank())
    run = None

    def start_tracking():
        nonlocal run
        try:
            run = common.start_wandb(
                config,
                f"{model_name}-{time.strftime('%Y%m%d-%H%M%S')}",
                config["tracking"]["log_directory"],
            )
        except Exception as error:
            run = None
            print(
                f"ERROR: W&B logging is disabled ({type(error).__name__}: {(str(error).splitlines() or [''])[0]}). Training continues without it.",
                file=sys.stderr,
                flush=True,
            )

    distributed.rank_zero_call(start_tracking)
    log_step = 0
    started = time.perf_counter()
    if state:
        history = state.get("history", [])
    else:
        history = []
    if state:
        stop_reason = state.get("training_stop_reason", "epoch_limit")
    else:
        stop_reason = "epoch_limit"
    if state and not state.get("epoch_complete", True):
        resume_progress = state.get("epoch_progress")
    else:
        resume_progress = None
    if state:
        peak_training_vram = state.get("peak_training_vram_bytes", 0)
    else:
        peak_training_vram = 0
    results_directory = Path(config["tracking"]["results_directory"])
    results_directory.mkdir(parents=True, exist_ok=True)

    def log_event(values):
        nonlocal log_step
        def write_log():
            return common.log_wandb(run, values, log_step)

        distributed.rank_zero_call(write_log)
        log_step += 1

    def publish_best():
        nonlocal best_commit
        if not upload_repo:
            return {}

        def upload():
            try:
                return common.upload_checkpoint(best_path, upload_repo, upload_filename)
            except Exception as error:
                print(
                    f"ERROR: Hugging Face upload skipped ({type(error).__name__}: {(str(error).splitlines() or [''])[0]}). Training continues; the best checkpoint stays at {best_path}.",
                    file=sys.stderr,
                    flush=True,
                )
                return None

        best_commit = distributed.rank_zero_call(upload)
        if best_commit is None:
            return {}
        manifest = {
            "repo_id": upload_repo,
            "filename": upload_filename,
            "revision": best_commit,
            "validation_loss": best_loss,
            "epoch": best_epoch + 1,
            "optimizer_step": global_step,
        }

        def save_manifest():
            (results_directory / f"{model_name}_checkpoint.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"Published best checkpoint: validation_loss={best_loss:.6f}, revision={best_commit}",
                flush=True,
            )

        distributed.rank_zero_call(save_manifest)
        return {
            "checkpoint/validation_loss": best_loss,
            "checkpoint/url": f"https://huggingface.co/{upload_repo}/tree/{best_commit}",
        }

    def select_best(validation, epoch, progress):
        nonlocal best_loss, best_epoch, best_commit
        if validation["validation_loss"] < best_loss:
            best_loss = validation["validation_loss"]
            best_epoch = epoch
            best_commit = None

            def save_best():
                return common.save_checkpoint(
                    best_path,
                    base_model,
                    None,
                    epoch,
                    config,
                    vocabulary,
                    validation_loss=best_loss,
                    global_step=global_step,
                    data_fingerprints=data_fingerprints,
                    checkpoint_format=data.TASK,
                )

            distributed.rank_zero_call(save_best)
            snapshot_state(epoch, False, progress)
            return publish_best()
        return {}

    def snapshot_state(epoch, epoch_complete, progress):
        nonlocal peak_training_vram
        if device.type == "cuda":
            peak_training_vram = max(
                peak_training_vram, torch.cuda.max_memory_allocated(device)
            )
        peak_training_vram = distributed.maximum(peak_training_vram, device)
        rng_states = distributed.gather_rng(device)
        extra = {
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "global_step": global_step,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "best_commit": best_commit,
            "torch_rng_state": torch.get_rng_state(),
            "history": history,
            "peak_training_vram_bytes": peak_training_vram,
            "epoch_complete": epoch_complete,
            "processed_examples": progress["examples"],
            "epoch_progress": progress,
            "rank_rng_states": rng_states,
            "training_world_size": distributed.world_size(),
        }
        extra.update(
            data_fingerprints=data_fingerprints,
            batching_policy=batching_policy,
            schedule_total_steps=total_steps,
            training_stop_reason=stop_reason,
            checkpoint_format=data.TASK,
        )
        extra["validation_early_stopping"] = validation_stopping.state_dict()
        if device.type == "cuda":
            extra["cuda_rng_states"] = [torch.cuda.get_rng_state(device)]
        def save_last():
            return common.save_checkpoint(
                last_path, base_model, optimizer, epoch, config, vocabulary, **extra
            )

        distributed.rank_zero_call(save_last)

    parameter_count = metrics.count_parameters(model)
    try:
        log_event(
            {
                "model/parameters": parameter_count,
                "data/train_examples": len(train_examples),
                "data/training_units_per_epoch": training_units,
                "data/validation_examples": len(validation_examples),
                "training/planned_optimizer_steps": total_steps,
                "training/time_budget_seconds": time_limit,
                "runtime/world_size": distributed.world_size(),
            }
        )
        if upload_repo and best_epoch is not None and best_commit is None:
            if not best_path.exists():
                raise FileNotFoundError(
                    "Resuming pending publication requires the selected best.pt companion"
                )
            log_event(publish_best())
            snapshot_state(start_epoch, False, resume_progress)
        for epoch in range(start_epoch, training_config["epochs"]):
            if max_steps is not None and global_step >= max_steps:
                stop_reason = "step_budget"
                break
            if stop_reason == "early_stopping" or validation_stopping.stopped:
                stop_reason = "early_stopping"
                break
            sampler = getattr(train_loader, "batch_sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            epoch_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def on_step(values):
                nonlocal global_step, stop_reason, last_validation_step, last_validation
                progress = values.pop("epoch_progress")
                if not values["train/skipped_update"]:
                    global_step += 1
                values["optimizer_step"] = global_step
                values["epoch"] = epoch + 1
                if time_limit is not None:
                    def budget_expired():
                        return time.perf_counter() - run_started >= time_limit

                    if distributed.rank_zero_call(budget_expired):
                        snapshot_state(epoch, False, progress)
                        log_event({**values, "training/time_budget_reached": True})
                        raise TrainingTimeLimit(progress)
                validation_interval = training_config.get(
                    "validation_every_steps", 1000
                )
                first_validation_step = training_config.get("first_validation_step")
                should_validate = bool(
                    validation_interval and global_step % validation_interval == 0
                )
                should_validate = (
                    should_validate or global_step == first_validation_step
                )
                checkpoint_interval = config.get("runtime", {}).get(
                    "checkpoint_every_steps", 100
                )
                checkpoint_due = bool(
                    checkpoint_interval and global_step % checkpoint_interval == 0
                )
                if (
                    global_step
                    and checkpoint_due
                    and not should_validate
                    and not values["train/skipped_update"]
                ):
                    snapshot_state(epoch, False, progress)
                    if distributed.rank() == 0:
                        print(
                            f"Checkpoint step {global_step}: processed_examples={progress['examples']}, train_loss={progress['loss_sum'] / progress['tokens']:.6f}",
                            flush=True,
                        )
                if (
                    global_step
                    and should_validate
                    and not values["train/skipped_update"]
                ):
                    snapshot_state(epoch, False, progress)

                    def check_validation():
                        return validate_with_probe(
                            base_model,
                            validation_loader,
                            validation_examples,
                            vocabulary,
                            config,
                            device,
                        )

                    validation = distributed.rank_zero_call(check_validation)
                    last_validation_step, last_validation = global_step, validation
                    if validation_stopping.update(
                        validation["validation_loss"], global_step
                    ):
                        stop_reason = "early_stopping"
                    values["early_stopping/stale_checks"] = validation_stopping.bad_checks
                    values.update(validation)
                    values.update(select_best(validation, epoch, progress))
                    snapshot_state(epoch, False, progress)
                    if distributed.rank() == 0:
                        print(
                            f"Epoch {epoch + 1}, step {global_step}: validation_loss={validation['validation_loss']:.6f}",
                            flush=True,
                        )
                if (
                    global_step % training_config.get("logging_steps", 10) == 0
                    or "validation_loss" in values
                ):
                    log_event(values)
                if stop_reason == "early_stopping":
                    raise TrainingEarlyStop(progress)
                if max_steps is not None and global_step >= max_steps:
                    raise TrainingStepLimit(progress)

            epoch_interrupted = False
            try:
                train_result = train_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    vocabulary["target"]["special_tokens"]["pad"],
                    training_config,
                    scaler,
                    scheduler,
                    on_step,
                    skip_examples=resume_progress["examples"] if resume_progress else 0,
                    initial_progress=resume_progress,
                )
            except TrainingTimeLimit as error:
                epoch_interrupted = True
                stop_reason = "time_budget"
                train_result = {
                    **error.progress,
                    "train_loss": error.progress["loss_sum"] / error.progress["tokens"],
                }
            except TrainingStepLimit as error:
                epoch_interrupted = True
                stop_reason = "step_budget"
                train_result = {
                    **error.progress,
                    "train_loss": error.progress["loss_sum"] / error.progress["tokens"],
                }
            except TrainingEarlyStop as error:
                epoch_interrupted = error.progress["examples"] < training_units
                stop_reason = "early_stopping"
                train_result = {
                    **error.progress,
                    "train_loss": error.progress["loss_sum"] / error.progress["tokens"],
                }
            resume_progress = None
            snapshot_state(epoch, False, train_result)
            if last_validation_step == global_step:
                validation = last_validation
            else:
                def check_validation():
                    return validate_with_probe(
                        base_model,
                        validation_loader,
                        validation_examples,
                        vocabulary,
                        config,
                        device,
                    )

                validation = distributed.rank_zero_call(check_validation)
            last_validation_step, last_validation = global_step, validation
            early_stopped = validation_stopping.update(
                validation["validation_loss"], global_step
            )
            checkpoint_metrics = select_best(validation, epoch, train_result)
            if early_stopped and not epoch_interrupted:
                stop_reason = "early_stopping"
            if device.type == "cuda":
                peak_training_vram = max(
                    peak_training_vram, torch.cuda.max_memory_allocated(device)
                )
            values = {
                "epoch": epoch + 1,
                "optimizer_step": global_step,
                **train_result,
                **validation,
                **checkpoint_metrics,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "epoch_complete": not epoch_interrupted,
                "training/peak_vram_bytes": peak_training_vram,
                "early_stopping/stale_checks": validation_stopping.bad_checks,
            }
            history.append(values)
            log_event(values)
            snapshot_state(epoch, not epoch_interrupted, train_result)

            def save_history():
                (results_directory / f"{model_name}_history.json").write_text(
                    json.dumps(history, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"Epoch {epoch + 1}: train_loss={train_result['train_loss']:.6f}, validation_loss={validation['validation_loss']:.6f}, seconds={values['epoch_seconds']:.1f}",
                    flush=True,
                )

            distributed.rank_zero_call(save_history)
            if epoch_interrupted:
                break
            if early_stopped:
                break
        del optimizer, scheduler, scaler, state

        def final_evaluation():
            nonlocal log_step
            if not best_path.exists():
                raise FileNotFoundError(
                    "The selected local best checkpoint is missing; resume requires its best.pt companion"
                )
            best = common.load_checkpoint(best_path, device)
            base_model.load_state_dict(best["model_state_dict"])
            del best
            if device.type == "cuda":
                torch.cuda.empty_cache()
            base_model.eval()
            flops_row = validation_loader.dataset[0]
            flops_identifier = flops_row["id"]
            example_batch = move_batch(data.collate_chunks([flops_row]), device)
            report = {
                "model": model_name,
                "parameters": parameter_count,
                "best_validation_loss": best_loss,
                "best_epoch": best_epoch + 1,
                "optimizer_steps": global_step,
                "peak_training_vram_bytes": peak_training_vram,
                "training_stop_reason": stop_reason,
                "training_time_limit_seconds": time_limit,
                "huggingface": {
                    "repo_id": upload_repo,
                    "filename": upload_filename,
                    "revision": best_commit,
                },
                "data_fingerprints": dict(data_fingerprints),
                "schedule_total_steps": total_steps,
                "max_optimizer_steps": max_steps,
                "flops": metrics.measure_flops(
                    base_model, example_batch, config["metrics"]["flops_convention"]
                ),
                "flops_reference": {
                    "validation_id": flops_identifier,
                    "batch_size": 1,
                    "mode": "single_chunk_forward",
                    "includes_context_overlap": True,
                },
                "epoch_validation": "position_aligned_loss",
                "final_evaluation": "raw_ciphertext_learned_blank",
                "training_chunks": training_units,
                "chunk_size": config[model_name]["tokenization"]["chunk_size"],
                "context_overlap": config[model_name]["tokenization"]["context_overlap"],
            }
            del example_batch
            for split, examples in [
                ("validation", validation_examples),
                ("test", data.load_examples(config, "test")),
            ]:
                split_metrics, predictions = score_split(
                    base_model, examples, split, vocabulary, config, device
                )
                report["data_fingerprints"][split] = data.fingerprint_examples(examples)
                report.setdefault("character_coverage", {})[split] = (
                    data.character_coverage(examples, vocabulary)
                )
                report[split] = split_metrics
                common.log_wandb(
                    run,
                    {f"{split}/{key}": value for key, value in split_metrics.items()},
                    log_step,
                )
                log_step += 1
                prediction_directory = config["training"].get(
                    "prediction_directory", config["inference"]["output_directory"]
                )
                output_path = Path(prediction_directory) / config["inference"][
                    "split_filename"
                ].format(split=split)
                write_predictions(output_path, predictions)
            report["total_seconds"] = time.perf_counter() - started
            path = results_directory / f"{model_name}_results.json"
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            common.log_wandb(
                run,
                {
                    "training/total_seconds": report["total_seconds"],
                    "checkpoint/best_epoch": best_epoch + 1,
                },
                log_step,
            )
            log_step += 1
            print(f"Saved final metrics to {path}", flush=True)
            return report

        return distributed.rank_zero_call(final_evaluation)
    finally:
        try:
            if distributed.rank() == 0:
                common.finish_wandb(run)
        finally:
            if distributed.active():
                torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train a cipher decryption model.")
    parser.add_argument("--config")
    parser.add_argument(
        "--model", choices=["transformer", "mamba", "deltanet", "hybrid"]
    )
    parser.add_argument("--resume", nargs="?", const="last")
    args = parser.parse_args()
    run_training(
        args.config or f"configs/{args.model or 'hybrid'}.yaml",
        args.model,
        args.resume,
    )


if __name__ == "__main__":
    main()
