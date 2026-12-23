import os
import time
from contextlib import nullcontext
from datetime import timedelta

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence


def active():
    return dist.is_available() and dist.is_initialized()


def rank():
    if active():
        return dist.get_rank()
    return 0


def world_size():
    if active():
        return dist.get_world_size()
    return 1


def initialize(device):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        if device.type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(days=7),
        )
    return device


def rank_zero_call(function):
    if not active():
        return function()
    result = [None]
    if rank() == 0:
        try:
            result[0] = {"value": function(), "error": None}
        except BaseException as error:
            result[0] = {"value": None, "error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(result, src=0)
    if result[0]["error"] is not None:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]


def wrap(model, device):
    if not active():
        return model
    if device.type == "cuda":
        device_ids = [device.index]
    else:
        device_ids = None
    return DistributedDataParallel(
        model, device_ids=device_ids, broadcast_buffers=False
    )


def gather_rng(device):
    state = {"torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    if not active():
        return [state]
    states = [None] * world_size()
    dist.all_gather_object(states, state)
    return states


def maximum(value, device):
    if not active():
        return value
    tensor = torch.tensor(value, dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def restore_rng(state, device, seed):
    states = state.get("rank_rng_states", [])
    if len(states) == world_size():
        selected = states[rank()]
        torch.set_rng_state(selected["torch"].cpu())
        if device.type == "cuda" and "cuda" in selected:
            torch.cuda.set_rng_state(selected["cuda"].cpu(), device)
    elif rank() == 0 and "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_states" in state:
            torch.cuda.set_rng_state(state["cuda_rng_states"][0].cpu(), device)
    else:
        torch.manual_seed(seed + rank())
        if device.type == "cuda":
            torch.cuda.manual_seed(seed + rank())


def global_groups(loader, batch_size, pad_id, skip_examples):
    remaining = skip_examples
    group = []
    for batch in loader:
        for index in range(batch["target_output"].size(0)):
            if remaining:
                remaining -= 1
                continue
            length = int(batch["source"][index].ne(pad_id).sum())
            if not length:
                raise ValueError("Distributed training requires nonempty sequences")
            group.append(
                {
                    "source": batch["source"][index, :length],
                    "positions": batch["positions"][index, :length],
                    "target_output": batch["target_output"][index, :length],
                    "id": batch["ids"][index],
                }
            )
            if len(group) == batch_size:
                yield group
                group = []
    if remaining:
        raise ValueError("The saved example cursor exceeds the current training split")
    if group:
        yield group


# split a global batch so each GPU gets a similar amount of work
def partition_group(group, workers):
    assignments = [[] for _ in range(workers)]
    costs = [0] * workers
    weighted = []
    for index, row in enumerate(group):
        length = row["source"].size(0)
        weighted.append((3 * length * length, index))
    def largest_cost_first(item):
        return -item[0], item[1]

    def worker_load(worker):
        return costs[worker], len(assignments[worker]), worker

    for cost, index in sorted(weighted, key=largest_cost_first):
        destination = min(range(workers), key=worker_load)
        assignments[destination].append(index)
        costs[destination] += cost
    sorted_assignments = []
    for indices in assignments:
        sorted_assignments.append(sorted(indices))
    return sorted_assignments


def local_batches(group, indices, token_budget, pad_id):
    batches = []
    current = []
    longest = 0
    for index in indices:
        row = group[index]
        length = max(longest, row["source"].size(0))
        if current and length * (len(current) + 1) > token_budget:
            batches.append(current)
            current = []
            longest = 0
        current.append(row)
        longest = max(longest, row["source"].size(0))
    if current:
        batches.append(current)
    result = []
    for rows in batches:
        batch = {}
        for key in ["source", "positions", "target_output"]:
            batch[key] = pad_sequence(
                [row[key] for row in rows], batch_first=True, padding_value=pad_id
            )
        batch["ids"] = [row["id"] for row in rows]
        result.append(batch)
    return result


def train_epoch(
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
):
    batch_size = training_config.get("batch_size", 64)
    initial_progress = initial_progress or {}
    total_loss = initial_progress.get("loss_sum", 0.0)
    total_tokens = initial_progress.get("tokens", 0)
    total_examples = initial_progress.get("examples", 0)
    if total_examples != skip_examples:
        raise ValueError(
            "Resume progress must account for exactly the skipped examples"
        )
    optimizer_steps = initial_progress.get("optimizer_steps", 0)
    skipped_steps = initial_progress.get("skipped_optimizer_steps", 0)
    previous_seconds = initial_progress.get("seconds", 0.0)
    amp = device.type == "cuda" and training_config.get("mixed_precision", {}).get(
        "enabled_on_cuda", True
    )
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    started = time.perf_counter()
    model.train()
    for group in global_groups(loader, batch_size, pad_id, skip_examples):
        indices = partition_group(group, world_size())[rank()]
        batches = local_batches(
            group, indices or [0], training_config.get("token_budget", 4096), pad_id
        )
        global_tokens = sum(int(row["target_output"].ne(pad_id).sum()) for row in group)
        local_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(batches):
            moved_batch = {}
            for key, value in batch.items():
                if torch.is_tensor(value):
                    moved_batch[key] = value.to(device)
                else:
                    moved_batch[key] = value
            batch = moved_batch
            if index + 1 < len(batches):
                context = model.no_sync()
            else:
                context = nullcontext()
            with context:
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp
                ):
                    logits = model(batch)
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        batch["target_output"].reshape(-1),
                        ignore_index=pad_id,
                        reduction="sum",
                    )
                    if not indices:
                        loss = loss * 0
                scaler.scale(loss / batch_size).backward()
            local_loss += loss.detach().item()
        loss_total = torch.tensor(local_loss, dtype=torch.float64, device=device)
        dist.all_reduce(loss_total)
        if not torch.isfinite(loss_total):
            raise FloatingPointError("The distributed training loss became non-finite")
        scaler.unscale_(optimizer)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(world_size() * batch_size / global_tokens)
        gradient_norm = None
        if training_config.get("gradient_clip", 1.0) is not None:
            gradient_norm = float(
                nn.utils.clip_grad_norm_(
                    model.parameters(), training_config.get("gradient_clip", 1.0)
                )
            )
        learning_rate = optimizer.param_groups[0]["lr"]
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < scale
        if skipped:
            skipped_steps += 1
        else:
            optimizer_steps += 1
            if scheduler is not None:
                scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        total_loss += loss_total.item()
        total_tokens += global_tokens
        total_examples += len(group)
        if on_step is not None:
            on_step(
                {
                    "train/update_loss": loss_total.item() / global_tokens,
                    "train/update_tokens": global_tokens,
                    "train/update_examples": len(group),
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
