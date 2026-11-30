"""Run a model over Spider examples and write a run folder the evaluator can score.

This module holds the pieces; scripts/run_inference.py is the command-line entry point.

    extract_sql(text)      pull the SQL out of a model's reply (None when there is none)
    run_inference(...)     for each example: prompt -> model -> extract -> one line in
                           runs/<run_id>/predictions.jsonl, plus runs/<run_id>/run.json

Four systems are supported: "mistral7b-base" (Ollama, served locally), "flant5"
(Hugging Face transformers), "heuristic" (rules, in text2sql/heuristic.py) and "bilstm"
(the trained seq2seq baseline, in text2sql/bilstm.py). Each is a small backend class with
the same shape.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

from text2sql.schema_serializer import serialize_schema
from text2sql.spider import Example, data_root, load_examples

# A fenced block: ```sql ... ``` (the language tag is optional).
_FENCE = re.compile(r"```[ \t]*([A-Za-z]*)[ \t]*\n?(.*?)```", re.DOTALL)
# Where SQL can start. WITH needs "name AS (" so ordinary English "with ..." is ignored.
_SQL_START = re.compile(r"\b(?:SELECT\b|WITH\s+\w+\s+AS\s*\()", re.IGNORECASE)
_SQL_START_LINE = re.compile(r"^[ \t]*((?:SELECT\b|WITH\s+\w+\s+AS\s*\().*)", re.IGNORECASE | re.DOTALL | re.MULTILINE)


def _statement_end(text: str) -> int:
    """Index where the first statement ends: a ';' or a blank line, outside quotes."""
    quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                if text[i + 1 : i + 2] == quote:  # '' inside a literal is an escaped quote
                    i += 1
                else:
                    quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == ";":
            return i
        elif ch == "\n" and re.match(r"\n[ \t]*\r?\n", text[i:]):
            return i
        i += 1
    return len(text)


def _first_statement(text: str) -> str | None:
    """The first SELECT/WITH statement in `text`, or None."""
    match = _SQL_START_LINE.search(text)  # prefer SQL that begins a line
    start = match.start(1) if match else None
    if start is None:
        match = _SQL_START.search(text)
        start = match.start() if match else None
    if start is None:
        return None
    rest = text[start:]
    sql = rest[: _statement_end(rest)].strip()
    return sql or None


def extract_sql(text: str | None) -> str | None:
    """Return the SQL in a model's reply exactly as written (no cleanup), or None.

    - A ``` fenced block is used if it holds a SELECT/WITH query; otherwise the whole
      reply is searched.
    - The query ends at the first ';' or blank line that is not inside quotes. The ';'
      itself is not kept; the evaluator strips trailing semicolons anyway.
    - Never returns an empty string: no SQL means None (the evaluator rejects "").
    """
    if not text or not text.strip():
        return None
    for fence in _FENCE.finditer(text):
        sql = _first_statement(fence.group(2))
        if sql:
            return sql
    return _first_statement(text)


# --------------------------------------------------------------------------- schemas and prompts


def load_schema_entries(root: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Raw tables.json entries keyed by db_id (serialize_schema wants the raw entry)."""
    entries = json.loads((data_root(root) / "tables.json").read_text(encoding="utf-8"))
    return {entry["db_id"]: entry for entry in entries}


def flant5_schema_text(entry: dict[str, Any]) -> str:
    """The FLAN-T5 model card's schema format: 'table1(colA,colB), table2(colC)'."""
    columns: dict[int, list[str]] = {i: [] for i in range(len(entry["table_names_original"]))}
    for table_index, name in entry["column_names_original"]:
        if table_index >= 0:  # index -1 is Spider's placeholder for "*"
            columns[table_index].append(name)
    return ", ".join(f"{table}({','.join(columns[i])})" for i, table in enumerate(entry["table_names_original"]))


def build_flant5_prompt(entry: dict[str, Any], question: str) -> str:
    # Exact template from the model card (juierror/flan-t5-text2sql-with-schema-v2).
    return f"convert question and table into SQL query. tables: {flant5_schema_text(entry)}. question: {question}"


MISTRAL_INSTRUCTION = (
    "You are an expert at writing SQLite queries. Given a database schema and a question, "
    "write one SQL query that answers the question. Reply with the SQL query only."
)


def build_mistral_prompt(entry: dict[str, Any], question: str) -> str:
    return f"{MISTRAL_INSTRUCTION}\n\n{serialize_schema(entry)}\n\nQuestion: {question}\nSQL:"


# --------------------------------------------------------------------------- backends
# A backend has: name, prompt_version, schema_format_version, decoding, build_prompt(),
# generate(prompt) -> reply text, model_string(), and notes() (extra facts for run.json).
# generate() may raise TimeoutError; any other exception is recorded as status "error".


def _ollama_exe() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    candidate = Path(local) / "Programs" / "Ollama" / "ollama.exe" if local else None
    return str(candidate) if candidate and candidate.is_file() else None


def parse_ollama_ps(output: str, model: str) -> str | None:
    """The PROCESSOR column of `ollama ps` for `model` (e.g. '100% GPU'), or None."""
    lines = [line for line in output.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    header = lines[0]
    start = header.find("PROCESSOR")
    if start < 0:
        return None
    ends = [header.find(col, start) for col in ("UNTIL", "CONTEXT") if header.find(col, start) > 0]
    end = min(ends) if ends else len(header) + 40
    for line in lines[1:]:
        if line.startswith(model):
            return line[start:end].strip() or None
    return None


class OllamaBackend:
    name = "mistral7b-base"
    prompt_version = "mistral_sql_v1"
    schema_format_version = "serialize_schema_v1"

    def __init__(self, model: str = "mistral", host: str = "http://localhost:11434", timeout_s: float = 120.0):
        self.model, self.host, self.timeout_s = model, host, timeout_s
        self.decoding = {"temperature": 0, "seed": 0, "num_predict": 256}
        self.processor: str | None = None

    def build_prompt(self, entry: dict[str, Any], question: str) -> str:
        return build_mistral_prompt(entry, question)

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            self.host + path, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (socket.timeout, TimeoutError) as exc:
            raise TimeoutError(f"Ollama did not answer within {timeout}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError(f"Ollama did not answer within {timeout}s") from exc
            raise

    def generate(self, prompt: str) -> str:
        reply = self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": self.decoding,
            },
            self.timeout_s,
        )
        if self.processor is None:  # the model is loaded now, so `ollama ps` can show where it runs
            self.processor = self._read_processor()
        return reply["message"]["content"]

    def _read_processor(self) -> str:
        exe = _ollama_exe()
        if exe is None:
            return "unknown (ollama command not found)"
        out = subprocess.run([exe, "ps"], capture_output=True, text=True, timeout=30).stdout
        return parse_ollama_ps(out, self.model) or "unknown (model not listed by `ollama ps`)"

    def model_string(self) -> str:
        """'ollama:mistral' plus what Ollama reports about it (the same data as `ollama show`)."""
        show = self._post("/api/show", {"model": self.model}, 30)
        details = show.get("details", {})
        digest = ""
        try:  # the model's id (as in `ollama list`) comes from the GET endpoint /api/tags
            with urllib.request.urlopen(self.host + "/api/tags", timeout=30) as response:
                for item in json.loads(response.read().decode("utf-8")).get("models", []):
                    if item.get("name") in (self.model, f"{self.model}:latest"):
                        digest = item.get("digest", "")[:12]
        except Exception:
            pass
        context = next((v for k, v in show.get("model_info", {}).items() if k.endswith(".context_length")), "?")
        return (
            f"ollama:{self.model} (id {digest or '?'}, architecture {details.get('family', '?')}, "
            f"parameters {details.get('parameter_size', '?')}, quantization {details.get('quantization_level', '?')}, "
            f"context length {context})"
        )

    def notes(self) -> str:
        return f"processor (from `ollama ps`): {self.processor or 'not read'}"


class FlanT5Backend:
    name = "flant5"
    prompt_version = "flant5_card_v1"
    schema_format_version = "flant5_card_compact_v1"
    hf_id = "juierror/flan-t5-text2sql-with-schema-v2"

    def __init__(self):
        import torch  # heavy imports live here so the rest of the module works without the [infer] extra
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.hf_id).to(self.device).eval()
        # Settings from the model card.
        self.decoding = {"num_beams": 10, "top_k": 10, "max_length": 512, "input_max_length": 512}

    def build_prompt(self, entry: dict[str, Any], question: str) -> str:
        return build_flant5_prompt(entry, question)

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, max_length=512, truncation=True, return_tensors="pt").input_ids.to(self.device)
        with self._torch.no_grad():
            outputs = self.model.generate(inputs=inputs, num_beams=10, top_k=10, max_length=512)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def model_string(self) -> str:
        # The cache stores files at .../snapshots/<commit hash>/config.json, so the folder name is the revision.
        revision = None
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(self.hf_id, "config.json")
            if isinstance(cached, str):
                revision = Path(cached).parent.name
        except Exception:
            pass
        return f"{self.hf_id}@{revision}" if revision else self.hf_id

    def notes(self) -> str:
        gpu = f" ({self._torch.cuda.get_device_name(0)})" if self.device == "cuda" else ""
        return f"device: {self.device}{gpu}; torch {self._torch.__version__}"



class MistralQLoRABackend:
    name = "mistral7b-qlora"
    prompt_version = "mistral_sql_v1"
    schema_format_version = "serialize_schema_v1"

    hf_id = "mistralai/Mistral-7B-Instruct-v0.3"

    def __init__(
        self,
        adapter: Path | str,
        max_new_tokens: int = 256,
    ):
        import torch
        import transformers
        import peft

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        from peft import PeftModel

        self._torch = torch
        self.adapter = Path(adapter)

        self.transformers_version = transformers.__version__
        self.peft_version = peft.__version__

        if not torch.cuda.is_available():
            raise RuntimeError(
                "QLoRA inference requires a CUDA GPU."
            )

        if not (
            self.adapter / "adapter_model.safetensors"
        ).is_file():
            raise FileNotFoundError(
                f"Adapter weights not found: {self.adapter}"
            )

        if not (
            self.adapter / "adapter_config.json"
        ).is_file():
            raise FileNotFoundError(
                f"Adapter config not found: {self.adapter}"
            )

        self.device = "cuda:0"
        self.max_new_tokens = max_new_tokens

        self.decoding = {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "num_beams": 1,
            "use_cache": True,
        }

        # Load the tokenizer saved during training
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.adapter)
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.padding_side = "left"

        # Match the original training quantization
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            self.hf_id,
            quantization_config=quantization_config,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )

        self.base_revision = getattr(
            base_model.config,
            "_commit_hash",
            None,
        )

        # Load the trained LoRA adapter
        self.model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter),
            is_trainable=False,
        )

        self.model.eval()
        self.model.config.use_cache = True

    def build_prompt(
        self,
        entry: dict[str, Any],
        question: str,
    ) -> str:

        return build_mistral_prompt(entry, question)

    def generate(self, prompt: str) -> str:

        # Match the chat template used during training
        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        input_length = inputs["input_ids"].shape[1]

        with self._torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                **self.decoding,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        generated_tokens = outputs[0, input_length:]

        return self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

    def model_string(self) -> str:

        base = self.hf_id

        if self.base_revision:
            base += f"@{self.base_revision}"

        return (
            f"{base} + Full QLoRA Adapter "
            "(4-bit NF4, rank 16)"
        )

    def notes(self) -> str:

        return (
            f"adapter: {self.adapter}; "
            f"device: {self.device}; "
            f"GPU: {self._torch.cuda.get_device_name(0)}; "
            f"torch: {self._torch.__version__}; "
            f"transformers: {self.transformers_version}; "
            f"peft: {self.peft_version}; "
            "quantization: 4-bit NF4; "
            "double quantization: enabled; "
            "compute dtype: float16; "
            "training steps: 2166; "
            "training epochs: 2; "
            "training samples: 8659"
        )


def make_backend(system: str, **options: Any):
    if system == "mistral7b-qlora":
        return MistralQLoRABackend(**options)
    if system == "mistral7b-base":
        return OllamaBackend(**options)
    if system == "flant5":
        return FlanT5Backend()
    if system == "heuristic":
        from text2sql.heuristic import HeuristicBackend

        return HeuristicBackend(**options)
    if system == "bilstm":
        from text2sql.bilstm import BiLSTMBackend

        return BiLSTMBackend(**options)
    raise ValueError(f"unknown system {system!r}; expected mistral7b-base, mistral7b-qlora, flant5, heuristic or bilstm")


# --------------------------------------------------------------------------- the run


def _git_commit() -> str | None:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def _prediction_line(example: Example, system: str, run_id: str, backend: Any, entry: dict[str, Any]) -> dict[str, Any]:
    """Run one example. Never raises: a failure becomes a line with status error/timeout."""
    status, pred_sql, raw = "error", None, ""
    start = time.perf_counter()
    try:
        raw = backend.generate(backend.build_prompt(entry, example.question))
        pred_sql = extract_sql(raw)
        status = "ok" if pred_sql is not None else "no_sql"
    except TimeoutError as exc:
        status, raw = "timeout", str(exc)
    except Exception as exc:  # the line must still be written
        status, raw = "error", f"{type(exc).__name__}: {exc}"
    return {
        "id": example.id,
        "db_id": example.db_id,
        "question": example.question,
        "system": system,
        "run_id": run_id,
        "status": status,
        "pred_sql": pred_sql,
        "raw_output": raw,
        "intermediate": None,
        "attempts": 1,
        "latency_ms": int(round((time.perf_counter() - start) * 1000)),
    }


def run_inference(
    system: str,
    backend: Any,
    split: str = "dev",
    limit: int | None = None,
    suffix: str = "a",
    runs_dir: Path | str = "runs",
    root: Path | str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Write runs/<run_id>/predictions.jsonl and run.json for the first `limit` examples."""
    examples = load_examples(split, root)
    if limit is not None:
        examples = examples[:limit]  # dev order, always
    entries = load_schema_entries(root)

    run_id = f"{system}_{date.today().isoformat()}_{suffix}"
    run_dir = Path(runs_dir) / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; pick another --suffix or delete it yourself")
    run_dir.mkdir(parents=True)

    lines = []
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, example in enumerate(examples, start=1):
            line = _prediction_line(example, system, run_id, backend, entries[example.db_id])
            lines.append(line)
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            if progress:
                print(f"[{i}/{len(examples)}] {example.id} {line['status']} {line['latency_ms']} ms", flush=True)

    seconds = [line["latency_ms"] / 1000 for line in lines]
    stats = {
        "examples": len(lines),
        "status_counts": {s: sum(line["status"] == s for line in lines) for s in sorted({line["status"] for line in lines})},
        "mean_seconds": statistics.mean(seconds) if seconds else None,
        "mean_seconds_after_first": statistics.mean(seconds[1:]) if len(seconds) > 1 else None,
        "median_seconds": statistics.median(seconds) if seconds else None,
    }
    notes = [f"{len(lines)} of {len(load_examples(split, root))} {split} examples (first {len(lines)}, dev order)"]
    notes.append(backend.notes())
    if stats["mean_seconds"] is not None:
        notes.append(f"mean latency {stats['mean_seconds']:.2f}s/example (first example, which may include model load, included)")
    info = {
        "run_id": run_id,
        "system": system,
        "model": backend.model_string(),
        "split": split,
        "prompt_version": backend.prompt_version,
        "schema_format_version": backend.schema_format_version,
        "decoding": backend.decoding,
        "git_commit": _git_commit(),
        "created": date.today().isoformat(),
        "notes": "; ".join(notes),
    }
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"run_dir": run_dir, "run_id": run_id, "stats": stats}
