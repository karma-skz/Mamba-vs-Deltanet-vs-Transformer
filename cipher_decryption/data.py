import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

TASK = "positional_tagger_v3"


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as input_file:
        for number, line in enumerate(input_file, 1):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{number}")
                records.append(record)
    return records


def pair_examples(
    cipher_records, plain_records, id_key, cipher_text_key, plain_text_key
):
    cipher_lookup = {}
    for record in cipher_records:
        identifier = record[id_key]
        if identifier in cipher_lookup:
            raise ValueError(f"Duplicate ciphertext ID: {identifier}")
        cipher_lookup[identifier] = record
    plain_lookup = {}
    for record in plain_records:
        identifier = record[id_key]
        if identifier in plain_lookup:
            raise ValueError(f"Duplicate plaintext ID: {identifier}")
        plain_lookup[identifier] = record
    if cipher_lookup.keys() != plain_lookup.keys():
        raise ValueError("Ciphertext and plaintext must have exactly the same IDs")
    examples = []
    for identifier, record in cipher_lookup.items():
        cipher = record[cipher_text_key]
        plain = plain_lookup[identifier][plain_text_key]
        if not isinstance(cipher, str) or not isinstance(plain, str):
            raise ValueError(f"Expected text strings for ID: {identifier}")
        examples.append({"id": identifier, "ciphertext": cipher, "text": plain})
    return examples


def load_split(cipher_path, plain_path, id_key, cipher_text_key, plain_text_key):
    return pair_examples(
        read_jsonl(cipher_path),
        read_jsonl(plain_path),
        id_key,
        cipher_text_key,
        plain_text_key,
    )


def load_examples(config, split):
    settings = config["data"]
    root = Path(settings.get("root", "data/cipher"))
    cipher = settings.get(f"{split}_cipher") or root / split / "cipher.jsonl"
    plain = settings.get(f"{split}_plain") or root / split / "cleaned.jsonl"
    return load_split(
        cipher,
        plain,
        settings.get("id_key", "id"),
        settings.get("cipher_text_key", "ciphertext"),
        settings.get("plain_text_key", "text"),
    )


def load_inputs(path, id_key, text_key):
    # ciphertext only, for decrypting without a reference
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL files in {path}")
    examples = []
    seen = set()
    for file in files:
        for row in read_jsonl(file):
            identifier = row[id_key]
            text = row[text_key]
            if identifier in seen:
                raise ValueError(f"Duplicate ID: {identifier}")
            if not isinstance(text, str):
                raise ValueError(f"Expected a string for ID: {identifier}")
            seen.add(identifier)
            examples.append({"id": identifier, "ciphertext": text})
    return examples


def build_character_vocabulary(texts, special_tokens):
    if special_tokens != {"pad": 0, "unk": 1, "bos": 2, "eos": 3}:
        raise ValueError("Character tokenization requires pad=0, unk=1, bos=2, eos=3")
    alphabet = set()
    for text in texts:
        alphabet.update(text)
    symbols = [None] * 4 + sorted(alphabet)
    return {
        "unit": "character",
        "size": len(symbols),
        "symbols": symbols,
        "special_tokens": dict(special_tokens),
        "unknown_policy": "unk",
    }


@lru_cache(maxsize=8)
def character_ids(symbols):
    mapping = {}
    for index, symbol in enumerate(symbols):
        if symbol is not None:
            mapping[symbol] = index
    return mapping


def encode_text(text, vocabulary):
    mapping = character_ids(tuple(vocabulary["symbols"]))
    unk = vocabulary["special_tokens"]["unk"]
    return [mapping.get(symbol, unk) for symbol in text]


def decode_tokens(token_ids, vocabulary):
    special = vocabulary["special_tokens"]
    characters = []
    for token in token_ids:
        token = int(token)
        if token == special["eos"]:
            break
        if token == special["unk"]:
            characters.append("\ufffd")
        elif token not in [special["pad"], special["bos"]]:
            if token < 0 or token >= vocabulary["size"]:
                raise ValueError(f"Invalid token ID: {token}")
            characters.append(vocabulary["symbols"][token])
    return "".join(characters)


def fingerprint_examples(examples):
    digest = hashlib.sha256()
    for row in examples:
        record = {}
        for key in ("id", "ciphertext", "text"):
            if key in row:
                record[key] = row[key]
        encoded = json.dumps(
            record, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        ).encode("ascii")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def character_coverage(examples, vocabulary):
    report = {}
    for side, field in [("source", "ciphertext"), ("target", "text")]:
        if vocabulary[side].get("unit") != "character":
            continue
        known = character_ids(tuple(vocabulary[side]["symbols"]))
        count = 0
        total = 0
        symbols = set()
        for row in examples:
            text = row.get(field, "")
            total += len(text)
            for symbol in text:
                if symbol not in known:
                    count += 1
                    symbols.add(symbol)
        report[f"{side}_unknown_characters"] = count
        report[f"{side}_unknown_symbols"] = sorted(symbols)
        report[f"{side}_characters"] = total
        if total:
            report[f"{side}_unknown_rate"] = count / total
        else:
            report[f"{side}_unknown_rate"] = 0.0
    return report


class TokenBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, token_budget, shuffle, seed):
        self.lengths = lengths
        self.batch_size = batch_size
        self.token_budget = token_budget
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.batches = None

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.batches = None

    def get_batches(self):
        if self.batches is not None:
            return self.batches
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        batches = []
        for start in range(0, len(indices), 2048):
            def combined_length(index):
                return sum(self.lengths[index])

            pool = sorted(indices[start : start + 2048], key=combined_length)
            batch = []
            source_max = 0
            target_max = 0
            for index in pool:
                source, target = self.lengths[index]
                next_source = max(source_max, source)
                next_target = max(target_max, target)
                if batch and (
                    len(batch) >= self.batch_size
                    or (next_source + next_target) * (len(batch) + 1)
                    > self.token_budget
                ):
                    batches.append(batch)
                    batch = []
                    source_max = 0
                    target_max = 0
                batch.append(index)
                source_max = max(source_max, source)
                target_max = max(target_max, target)
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        self.batches = batches
        return batches

    def __iter__(self):
        return iter(self.get_batches())

    def __len__(self):
        return len(self.get_batches())


def build_positional_vocabulary(examples, settings):
    tokenization = settings["tokenization"]
    source_texts = [row["ciphertext"] for row in examples]
    special = tokenization["special_tokens"]
    return {
        "task": TASK,
        "input_policy": "raw_ciphertext_learned_blank",
        "blank_id": 1,
        "source": build_character_vocabulary(source_texts, special),
        "target": build_character_vocabulary(
            (row["text"] for row in examples), special
        ),
    }


class PositionalChunks(Dataset):
    def __init__(self, examples, vocabulary, settings):
        tokenization = settings["tokenization"]
        self.chunk_size = tokenization["chunk_size"]
        self.overlap = tokenization["context_overlap"]
        for name, value, minimum in (
            ("chunk_size", self.chunk_size, 1),
            ("context_overlap", self.overlap, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.examples = examples
        self.sources = []
        self.targets = []
        self.chunks = []
        self.lengths = []
        vocabulary_sizes = []
        for side in ("source", "target"):
            vocabulary_sizes.append(vocabulary[side]["size"])
        if max(vocabulary_sizes) <= 65536:
            storage = np.uint16
        else:
            storage = np.int32
        # ciphertext symbols with no plaintext character get labelled BLANK
        alignment_noise = set(tokenization.get("alignment_noise_symbols", ""))
        seen = set()
        for row_index, row in enumerate(examples):
            identifier = row["id"]
            if identifier in seen:
                raise ValueError(f"Duplicate example ID: {identifier!r}")
            seen.add(identifier)
            ciphertext = row["ciphertext"]
            source = np.asarray(
                encode_text(ciphertext, vocabulary["source"]), dtype=storage
            )
            target = None
            if "text" in row:
                retained = []
                for index, symbol in enumerate(ciphertext):
                    if symbol not in alignment_noise:
                        retained.append(index)
                if len(row["text"]) != len(retained):
                    raise ValueError(
                        f"Training alignment length mismatch for {identifier!r}"
                    )
                plaintext = np.asarray(
                    encode_text(row["text"], vocabulary["target"]), dtype=storage
                )
                if np.any(plaintext == vocabulary["target"]["special_tokens"]["unk"]):
                    raise ValueError(f"Unknown plaintext character for {identifier!r}")
                target = np.full(len(ciphertext), vocabulary["blank_id"], dtype=storage)
                target[retained] = plaintext
            self.sources.append(source)
            self.targets.append(target)
            # overlapping chunks: the context is read but never scored
            for start in range(0, len(source), self.chunk_size):
                context_start = max(0, start - self.overlap)
                end = min(start + self.chunk_size, len(source))
                self.chunks.append((row_index, context_start, start, end))
                self.lengths.append((0, end - context_start))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        row_index, context_start, start, end = self.chunks[index]
        target = np.zeros(end - context_start, dtype=np.int64)
        if self.targets[row_index] is not None:
            target[start - context_start :] = self.targets[row_index][start:end]
        return {
            "id": self.examples[row_index]["id"],
            "source": self.sources[row_index][context_start:end],
            "positions": np.arange(context_start, end, dtype=np.int64),
            "target_output": target,
            "start": start,
            "end": end,
            "context_length": start - context_start,
        }


def collate_chunks(rows):
    maximum = max(len(row["source"]) for row in rows)
    batch = {}
    for name in ("source", "positions", "target_output"):
        batch[name] = torch.zeros(len(rows), maximum, dtype=torch.long)
    for index, row in enumerate(rows):
        for name in batch:
            batch[name][index, : len(row[name])] = torch.from_numpy(row[name].copy())
    for name in ("start", "end", "context_length"):
        batch[name] = []
        for row in rows:
            batch[name].append(row[name])
    batch["ids"] = []
    for row in rows:
        batch["ids"].append(row["id"])
    return batch


def make_positional_loader(examples, vocabulary, config, shuffle=False):
    settings = config[config["model"]]
    training = settings["training"]
    dataset = PositionalChunks(examples, vocabulary, settings)
    seed = training.get("seed", config.get("seed", 0))
    sampler = TokenBatchSampler(
        dataset.lengths,
        training["batch_size"],
        training.get("token_budget", 4096),
        shuffle,
        seed,
    )
    maximum = (
        settings["tokenization"]["chunk_size"]
        + settings["tokenization"]["context_overlap"]
    )
    if training.get("token_budget", 4096) < maximum:
        raise ValueError("token_budget must fit a full chunk plus its context overlap")
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_chunks,
        num_workers=training.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )
