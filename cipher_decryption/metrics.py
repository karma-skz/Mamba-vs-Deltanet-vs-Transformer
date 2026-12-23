from collections import Counter

import torch
from rapidfuzz.distance import Levenshtein
from torch.utils.flop_counter import FlopCounterMode

MAMBA_SCAN_FLOPS_PER_STATE = 9
DELTA_RULE_UNCOUNTED_FLOPS_PER_KEY_VALUE = 4


def _pairs(predictions, references):
    predictions, references = list(predictions), list(references)
    if len(predictions) != len(references):
        raise ValueError(
            "Predictions and references must contain the same number of examples"
        )
    return list(zip(predictions, references))


def _tokens(text, unit):
    if unit in ("character", "characters", "char"):
        return list(text)
    if unit in ("word", "words"):
        return text.split()
    raise ValueError(f"Unsupported metric unit: {unit}")


def _position_hits(output, target):
    return sum(left == right for left, right in zip(output, target))


def _example_accuracy(output, target):
    length = max(len(output), len(target))
    if length:
        return _position_hits(output, target) / length
    return 1.0


def positionwise_accuracy(predictions, references, unit="character"):
    pairs = _pairs(predictions, references)
    if not pairs:
        return 0.0
    accuracies = []
    for prediction, reference in pairs:
        output = _tokens(prediction, unit)
        target = _tokens(reference, unit)
        accuracies.append(_example_accuracy(output, target))
    return sum(accuracies) / len(pairs)


def pooled_positionwise_accuracy(predictions, references, unit="character"):
    hits = slots = 0
    for prediction, reference in _pairs(predictions, references):
        output, target = _tokens(prediction, unit), _tokens(reference, unit)
        hits += _position_hits(output, target)
        slots += max(len(output), len(target))
    if slots:
        return hits / slots
    return 1.0


def character_accuracy(predictions, references):
    return positionwise_accuracy(predictions, references, "character")


def word_accuracy(predictions, references):
    return positionwise_accuracy(predictions, references, "word")


def exact_match(predictions, references):
    pairs = _pairs(predictions, references)
    if pairs:
        return sum(prediction == reference for prediction, reference in pairs) / len(pairs)
    else:
        return 0.0


def alignment_identity(predictions, references, unit="character"):
    matched = slots = 0
    for prediction, reference in _pairs(predictions, references):
        target, output = _tokens(reference, unit), _tokens(prediction, unit)
        for tag, start, end, output_start, output_end in Levenshtein.opcodes(
            target, output
        ):
            slots += max(end - start, output_end - output_start)
            if tag == "equal":
                matched += end - start
    if slots:
        return matched / slots
    return 1.0


def precision_recall_f1(predictions, references, unit="character", averaging="macro"):
    true_positive, predicted, expected = Counter(), Counter(), Counter()
    for prediction, reference in _pairs(predictions, references):
        output, target = _tokens(prediction, unit), _tokens(reference, unit)
        predicted.update(output)
        expected.update(target)
        for left, right in zip(output, target):
            if left == right:
                true_positive[left] += 1
    if not predicted and not expected:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if averaging == "micro":
        matches = sum(true_positive.values())
        if predicted:
            precision = matches / sum(predicted.values())
        else:
            precision = 0.0
        if expected:
            recall = matches / sum(expected.values())
        else:
            recall = 0.0
        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        return {"precision": precision, "recall": recall, "f1": f1}
    if averaging != "macro":
        raise ValueError(f"Unsupported metric averaging: {averaging}")
    scores = []
    for label in predicted.keys() | expected.keys():
        if predicted[label]:
            precision = true_positive[label] / predicted[label]
        else:
            precision = 0.0
        if expected[label]:
            recall = true_positive[label] / expected[label]
        else:
            recall = 0.0
        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        scores.append((precision, recall, f1))
    averages = []
    for values in zip(*scores):
        averages.append(sum(values) / len(scores))
    precision, recall, f1 = averages
    return {"precision": precision, "recall": recall, "f1": f1}


def levenshtein_distance(prediction, reference):
    return Levenshtein.distance(prediction, reference)


def evaluate_text(predictions, references, metric_config=None):
    pairs = _pairs(predictions, references)
    predictions = [prediction for prediction, _ in pairs]
    references = [reference for _, reference in pairs]
    config = metric_config or {}
    distances = [
        levenshtein_distance(prediction, reference) for prediction, reference in pairs
    ]
    count = len(pairs)
    result = {
        "character_accuracy": character_accuracy(predictions, references),
        "word_accuracy": word_accuracy(predictions, references),
        "levenshtein_distance": sum(distances) / count if count else 0.0,
        "total_levenshtein_distance": sum(distances),
        "normalized_levenshtein_distance": (
            sum(
                distance / max(len(prediction), len(reference), 1)
                for (prediction, reference), distance in zip(pairs, distances)
            )
            / count
            if count
            else 0.0
        ),
        "exact_match": exact_match(predictions, references),
        "character_accuracy_pooled": pooled_positionwise_accuracy(
            predictions, references, "character"
        ),
        "word_accuracy_pooled": pooled_positionwise_accuracy(
            predictions, references, "word"
        ),
        "alignment_identity_character": alignment_identity(
            predictions, references, "character"
        ),
        "alignment_identity_word": alignment_identity(predictions, references, "word"),
    }
    result.update(
        precision_recall_f1(
            predictions,
            references,
            config.get("precision_recall_f1_unit") or "character",
            config.get("averaging") or "macro",
        )
    )
    return result


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def _forward(model, example_batch):
    if isinstance(example_batch, (tuple, list)):
        return model(*example_batch)
    return model(example_batch)


def _restore_modes(modes):
    for module, training in modes:
        module.training = training


def _first_input(args, kwargs, name):
    if args:
        return args[0]
    return kwargs[name]


# the generic FLOP counter misses the scans and the delta rule, so count those by hand
def _install_sequence_mixing_counters(model):
    totals = {
        "mamba_flops": 0,
        "mamba_calls": 0,
        "deltanet_flops": 0,
        "deltanet_calls": 0,
    }

    def mamba_counter(module, args, kwargs):
        batch, length = _first_input(args, kwargs, "x").shape[:2]
        width, states = module.config.d_inner, module.config.d_state
        totals["mamba_flops"] += (
            batch * length * width * (MAMBA_SCAN_FLOPS_PER_STATE * states + 2)
        )
        totals["mamba_calls"] += 1

    def mamba_backbone_counter(module, args, kwargs):
        batch, length = _first_input(args, kwargs, "hidden_states").shape[:2]
        width, states = module.config.d_inner, module.config.d_state
        layers = len(module.layers)
        totals["mamba_flops"] += (
            layers * batch * length * width * (MAMBA_SCAN_FLOPS_PER_STATE * states + 2)
        )
        totals["mamba_calls"] += layers

    def delta_counter(module, args, kwargs):
        batch, length = _first_input(args, kwargs, "hidden_states").shape[:2]
        if length <= 64:
            totals["deltanet_flops"] += (
                DELTA_RULE_UNCOUNTED_FLOPS_PER_KEY_VALUE
                * batch
                * length
                * module.num_heads
                * module.head_k_dim
                * module.head_v_dim
            )
        totals["deltanet_calls"] += 1

    handles = []
    for module in model.modules():
        kind = type(module).__name__
        if kind == "MambaBlock":
            handles.append(
                module.register_forward_pre_hook(mamba_counter, with_kwargs=True)
            )
        elif kind == "MambaBackbone":
            handles.append(
                module.register_forward_pre_hook(
                    mamba_backbone_counter, with_kwargs=True
                )
            )
        elif kind == "DeltaNet":
            handles.append(
                module.register_forward_pre_hook(delta_counter, with_kwargs=True)
            )
    return totals, handles


def measure_flops(model, example_batch, counting_convention="multiply_add_2"):
    if counting_convention not in (
        "multiply_add_2",
        "forward",
        "forward_multiply_add_2",
    ):
        raise ValueError(
            "Supported FLOPs convention: multiply_add_2 (one forward pass)"
        )
    modes = [(module, module.training) for module in model.modules()]
    totals, handles = _install_sequence_mixing_counters(model)
    try:
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            _forward(model, example_batch)
        counted = counter.get_total_flops()
        analytic = totals["mamba_flops"] + totals["deltanet_flops"]
        return {
            "flops": counted + analytic,
            "flops_counted": counted,
            "flops_sequence_mixing_analytic": analytic,
            "flops_mamba_scan_analytic": totals["mamba_flops"],
            "flops_delta_rule_analytic": totals["deltanet_flops"],
            "sequence_mixing_calls": {
                "mamba": totals["mamba_calls"],
                "deltanet": totals["deltanet_calls"],
            },
            "counting_convention": "forward_multiply_add_2",
            "input_shapes": (
                {
                    key: list(value.shape)
                    for key, value in example_batch.items()
                    if torch.is_tensor(value)
                }
                if isinstance(example_batch, dict)
                else None
            ),
            "coverage": "flops_counted is torch.utils.flop_counter.FlopCounterMode over one forward pass (matrix multiplications, convolutions and fused attention, multiply-add as 2 FLOPs). The analytic addition covers the Mamba selective scan at 9*d_inner*d_state+2*d_inner per token. For DeltaNet at length <=64, it adds 4*heads*d_k*d_v per token for the state read and update expressed as elementwise products and reductions; the output einsum is already counted. For longer chunkwise DeltaNet, its matrix products are already counted, so no recurrent-equivalent term is added. Other elementwise, normalization, softmax and embedding costs are excluded. This is forward-pass FLOPs for the stated input, not training or generation FLOPs.",
        }
    finally:
        for handle in handles:
            handle.remove()
        _restore_modes(modes)


