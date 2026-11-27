"""BiLSTM seq2seq baseline: question + serialized schema -> SQL.

The classical baseline from the proposal. It is meant as a reference point, not a
competitive system.

Model
    - Encoder: word embeddings + a bidirectional LSTM over
      `question <sep> serialize_schema(entry)`.
    - Decoder: an LSTM with Luong attention and input feeding.
    - Copy mechanism (pointer-generator): at every step the decoder mixes "generate a
      token from the output vocabulary" with "copy a token from the input". Spider's dev
      databases never appear in training, so without copying the model could not write
      their table or column names at all.

Text handling
    - Schema text and SQL outside quotes are lowercased (SQLite identifiers and keywords
      are case-insensitive, and the Spider evaluator lowercases too).
    - The question and the text inside SQL string literals keep their case, so a value
      such as 'France' can be copied from the question exactly.
    - String literals come out with single quotes.

Pieces
    tokenize_words / tokenize_text                 question / schema text -> tokens
    tokenize_sql / detokenize_sql                  SQL <-> tokens
    Vocab, build_vocabs                             token <-> id tables
    Seq2Seq                                         the network
    train(...)                                      training loop (scripts/train_bilstm.py)
    BiLSTMTranslator                                load a checkpoint and translate
    BiLSTMBackend                                   the backend run_inference expects

torch is imported lazily (see `_torch()`), so the tokenizer and vocab work without the
`bilstm` extra installed.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

PAD, UNK, BOS, EOS, SEP = "<pad>", "<unk>", "<bos>", "<eos>", "<sep>"
SPECIALS = (PAD, UNK, BOS, EOS, SEP)
PAD_ID, UNK_ID, BOS_ID, EOS_ID, SEP_ID = range(len(SPECIALS))

DEFAULT_CHECKPOINT = Path("models") / "bilstm" / "bilstm.pt"

# --------------------------------------------------------------------------- tokenization

# A decimal number, a word (an inner apostrophe is kept: "it's", "O'Brien"), a
# multi-character operator, or any other single character.
_WORD = re.compile(r"\d+\.\d+|\w+(?:'\w+)*|>=|<=|!=|<>|==|\|\||\S")
# A quoted string literal in SQL ('' or "" inside is an escaped quote).
_LITERAL = re.compile(r"'((?:[^']|'')*)'|\"((?:[^\"]|\"\")*)\"")
QUOTE = "'"
# "count (" is written "count(" when joining tokens back into SQL.
_FUNCTIONS = {"count", "sum", "avg", "min", "max", "abs", "length", "lower", "upper", "round"}


def tokenize_text(text: str, lower: bool = False) -> list[str]:
    """Split plain text (a question or schema) into words and punctuation."""
    tokens = _WORD.findall(text)
    return [t.lower() for t in tokens] if lower else tokens


_PEEL_LEFT = "\"'(%["
_PEEL_RIGHT = "?!,.;:)\"'%]"


def tokenize_words(text: str) -> list[str]:
    """Split a question (or the inside of a SQL literal) on whitespace, then peel
    punctuation off each chunk's ends: '"Beetle!"?' -> '"', 'Beetle', '!', '"', '?'.

    Inner punctuation stays, so values such as 'stanley.monahan@example.org', '8/' or
    '3.5' remain one token that can be copied whole. Case is kept.
    """
    tokens: list[str] = []
    for chunk in text.split():
        left: list[str] = []
        right: list[str] = []
        while chunk and chunk[0] in _PEEL_LEFT:
            left.append(chunk[0])
            chunk = chunk[1:]
        while chunk and chunk[-1] in _PEEL_RIGHT:
            right.append(chunk[-1])
            chunk = chunk[:-1]
        tokens.extend(left)
        if chunk:
            tokens.append(chunk)
        tokens.extend(reversed(right))
    return tokens


def tokenize_sql(sql: str) -> list[str]:
    """Split SQL into tokens. Outside literals: lowercased. Inside: case kept.

    A literal becomes QUOTE, its words, QUOTE, so each word can be copied from the
    question on its own.
    """
    tokens: list[str] = []
    pos = 0
    for match in _LITERAL.finditer(sql):
        tokens.extend(tokenize_text(sql[pos : match.start()], lower=True))
        if match.group(1) is not None:
            content = match.group(1).replace("''", "'")
        else:
            content = match.group(2).replace('""', '"')
        tokens.append(QUOTE)
        # a stray quote character inside the literal must not look like the QUOTE marker
        tokens.extend(t for t in tokenize_words(content) if t != QUOTE)
        tokens.append(QUOTE)
        pos = match.end()
    tokens.extend(tokenize_text(sql[pos:], lower=True))
    while tokens and tokens[-1] == ";":  # the evaluator ignores a trailing ';'
        tokens.pop()
    return tokens


def _join_literal(words: Sequence[str]) -> str:
    """Words inside a string literal -> 'quoted text'. Punctuation is glued on the usual
    side ("(sw)", "Beetle!", "St. Louis"); `%` (LIKE wildcards) on both sides."""
    text = ""
    for word in words:
        if text and not (word in _GLUE_LEFT or text[-1] in "(%" or word == "%"):
            text += " "
        text += word
    return QUOTE + text.replace("'", "''") + QUOTE


_GLUE_LEFT = {")", "!", "?", ",", ".", ":", ";"}


def detokenize_sql(tokens: Sequence[str]) -> str:
    """Join tokens back into a runnable SQL string.

    `t1 . name` -> `t1.name`, no space after `(` or before `)` and `,`, and literal
    contents joined with single spaces (no space around `%`, for LIKE patterns). An
    unclosed literal is closed at the end.
    """
    out: list[str] = []
    in_literal = False
    literal: list[str] = []

    def emit(piece: str) -> None:
        glued = piece in (")", ",", ".") or (piece == "(" and out and out[-1] in _FUNCTIONS)
        if out and not glued and not out[-1].endswith(("(", ".")):
            out.append(" ")
        out.append(piece)

    for token in tokens:
        if token in SPECIALS:
            continue
        if token == QUOTE:
            if in_literal:
                emit(_join_literal(literal))
                literal = []
            in_literal = not in_literal
            continue
        if in_literal:
            literal.append(token)
        else:
            emit(token)
    if in_literal:
        emit(_join_literal(literal))
    return "".join(out).strip()


def source_tokens(question: str, schema_text: str, max_len: int | None = None) -> list[str]:
    """`question <sep> schema`, cut to `max_len` tokens (the schema end is dropped first)."""
    tokens = tokenize_words(question) + [SEP] + tokenize_text(schema_text, lower=True)
    return tokens[:max_len] if max_len else tokens


# --------------------------------------------------------------------------- vocabularies


class Vocab:
    """A token <-> id table. The first ids are always the SPECIALS, in order."""

    def __init__(self, tokens: Iterable[str] = ()):
        self.itos: list[str] = list(SPECIALS)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        for token in tokens:
            self.add(token)

    def add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def id(self, token: str) -> int:
        return self.stoi.get(token, UNK_ID)

    @classmethod
    def from_counter(cls, counts: Counter, min_freq: int, max_size: int | None = None) -> "Vocab":
        kept = [t for t, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= min_freq and t not in SPECIALS]
        return cls(kept[:max_size] if max_size else kept)


def build_vocabs(
    pairs: Iterable[tuple[list[str], list[str]]], min_freq: int = 2, out_min_freq: int = 3
) -> tuple[Vocab, Vocab]:
    """Return (embedding vocab, output vocab) from (source tokens, SQL tokens) pairs.

    The embedding vocab is lowercased and shared by encoder and decoder. The output vocab
    keeps case and is what the decoder can *generate*; anything else must be copied.
    """
    shared, out = Counter(), Counter()
    for src, tgt in pairs:
        shared.update(t.lower() for t in src)
        shared.update(t.lower() for t in tgt)
        out.update(tgt)
    return Vocab.from_counter(shared, min_freq), Vocab.from_counter(out, out_min_freq)


@dataclass
class Encoded:
    """One example as ids, ready to batch."""

    src: list[int]  # embedding ids of the source tokens
    src_ext: list[int]  # each source token's id in the extended output space
    oovs: list[str]  # source tokens not in the output vocab; id = len(out_vocab) + index
    tgt: list[int] = field(default_factory=list)  # extended output ids of the SQL + EOS
    dec_in: list[int] = field(default_factory=list)  # embedding ids of BOS + SQL


def encode(src_tokens: list[str], vocab: Vocab, out_vocab: Vocab, tgt_tokens: list[str] | None = None) -> Encoded:
    oovs: list[str] = []
    src_ext: list[int] = []
    for token in src_tokens:
        if token in out_vocab:
            src_ext.append(out_vocab.id(token))
        else:
            if token not in oovs:
                oovs.append(token)
            src_ext.append(len(out_vocab) + oovs.index(token))
    enc = Encoded(src=[vocab.id(t.lower()) for t in src_tokens], src_ext=src_ext, oovs=oovs)
    if tgt_tokens is not None:
        for token in tgt_tokens:
            if token in out_vocab:
                enc.tgt.append(out_vocab.id(token))
            elif token in oovs:
                enc.tgt.append(len(out_vocab) + oovs.index(token))
            else:
                enc.tgt.append(UNK_ID)
        enc.tgt.append(EOS_ID)
        enc.dec_in = [BOS_ID] + [vocab.id(t.lower()) for t in tgt_tokens]
    return enc


# --------------------------------------------------------------------------- the network


def _torch():
    import torch

    return torch


@dataclass
class ModelConfig:
    vocab_size: int
    out_vocab_size: int
    emb_dim: int = 128
    hidden_dim: int = 256
    enc_layers: int = 1
    dropout: float = 0.3


def build_model(config: ModelConfig):
    """Create the Seq2Seq network (a torch.nn.Module) for `config`."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    class Seq2Seq(nn.Module):
        def __init__(self, cfg: ModelConfig):
            super().__init__()
            self.cfg = cfg
            h = cfg.hidden_dim
            self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=PAD_ID)
            self.drop = nn.Dropout(cfg.dropout)
            self.encoder = nn.LSTM(
                cfg.emb_dim,
                h,
                num_layers=cfg.enc_layers,
                bidirectional=True,
                batch_first=True,
                dropout=cfg.dropout if cfg.enc_layers > 1 else 0.0,
            )
            self.bridge_h = nn.Linear(2 * h, h)
            self.bridge_c = nn.Linear(2 * h, h)
            self.decoder = nn.LSTMCell(cfg.emb_dim + h, h)  # input feeding: previous attentional vector
            self.attn_key = nn.Linear(2 * h, h, bias=False)
            self.ctx_proj = nn.Linear(2 * h, h)
            self.attn_out = nn.Linear(2 * h, h)
            self.generator = nn.Linear(h, cfg.out_vocab_size)
            self.p_gen = nn.Linear(2 * h + cfg.emb_dim, 1)

        # -- encoder
        def encode(self, src, src_mask):
            lengths = src_mask.sum(1).clamp(min=1).cpu()
            emb = self.drop(self.embed(src))
            packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
            out, (h, c) = self.encoder(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
            # last layer, both directions -> decoder start state
            h = torch.cat([h[-2], h[-1]], dim=-1)
            c = torch.cat([c[-2], c[-1]], dim=-1)
            state = (torch.tanh(self.bridge_h(h)), torch.tanh(self.bridge_c(c)))
            return out, self.attn_key(out), state

        # -- one decoder step; returns log-probs over the extended vocabulary
        def step(self, inp, state, feed, enc_out, enc_keys, src_mask, src_ext, n_ext):
            emb = self.drop(self.embed(inp))
            h, c = self.decoder(torch.cat([emb, feed], dim=-1), state)
            scores = torch.bmm(enc_keys, h.unsqueeze(2)).squeeze(2)
            scores = scores.masked_fill(~src_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            ctx = self.ctx_proj(torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1))
            feed = torch.tanh(self.attn_out(torch.cat([ctx, h], dim=-1)))
            p_vocab = F.softmax(self.generator(self.drop(feed)), dim=-1)
            p_gen = torch.sigmoid(self.p_gen(torch.cat([ctx, h, emb], dim=-1)))
            dist = torch.zeros(inp.size(0), self.cfg.out_vocab_size + n_ext, device=inp.device)
            dist[:, : self.cfg.out_vocab_size] = p_gen * p_vocab
            dist = dist.scatter_add(1, src_ext, (1 - p_gen) * attn)
            return torch.log(dist + 1e-12), (h, c), feed

        def forward(self, src, src_ext, dec_in, n_ext):
            """Teacher-forced log-probs, shape (batch, target length, extended vocab)."""
            src_mask = src != PAD_ID
            enc_out, enc_keys, state = self.encode(src, src_mask)
            feed = enc_out.new_zeros(src.size(0), self.cfg.hidden_dim)
            steps = []
            for t in range(dec_in.size(1)):
                logp, state, feed = self.step(dec_in[:, t], state, feed, enc_out, enc_keys, src_mask, src_ext, n_ext)
                steps.append(logp)
            return torch.stack(steps, dim=1)

        @torch.no_grad()
        def greedy(self, src, src_ext, n_ext, ext_to_embed, max_len: int = 200):
            """Batched greedy decoding. `ext_to_embed` (batch, extended vocab) maps an
            output id to the embedding id fed back in. Returns a list of id lists."""
            src_mask = src != PAD_ID
            enc_out, enc_keys, state = self.encode(src, src_mask)
            batch = src.size(0)
            feed = enc_out.new_zeros(batch, self.cfg.hidden_dim)
            inp = torch.full((batch,), BOS_ID, dtype=torch.long, device=src.device)
            done = torch.zeros(batch, dtype=torch.bool, device=src.device)
            outputs = []
            for _ in range(max_len):
                logp, state, feed = self.step(inp, state, feed, enc_out, enc_keys, src_mask, src_ext, n_ext)
                logp[:, [PAD_ID, UNK_ID, BOS_ID, SEP_ID]] = float("-inf")  # never emit these
                pred = logp.argmax(dim=-1)
                pred = pred.masked_fill(done, PAD_ID)
                outputs.append(pred)
                done = done | (pred == EOS_ID)
                if bool(done.all()):
                    break
                inp = ext_to_embed.gather(1, pred.unsqueeze(1)).squeeze(1)
            ids = torch.stack(outputs, dim=1).tolist()
            result = []
            for row in ids:
                seq = []
                for i in row:
                    if i in (EOS_ID, PAD_ID):
                        break
                    seq.append(i)
                result.append(seq)
            return result

    return Seq2Seq(config)


# --------------------------------------------------------------------------- batching


def collate(batch: Sequence[Encoded], out_vocab: Vocab, vocab: Vocab, device: Any) -> dict[str, Any]:
    """Pad a list of Encoded into tensors on `device`."""
    torch = _torch()
    n_ext = max((len(e.oovs) for e in batch), default=0)
    src_len = max(len(e.src) for e in batch)

    def pad(rows: list[list[int]], length: int) -> Any:
        return torch.tensor([r + [PAD_ID] * (length - len(r)) for r in rows], dtype=torch.long, device=device)

    out = {
        "src": pad([e.src for e in batch], src_len),
        "src_ext": pad([e.src_ext for e in batch], src_len),
        "n_ext": n_ext,
        "oovs": [e.oovs for e in batch],
    }
    if batch[0].tgt:
        tgt_len = max(len(e.tgt) for e in batch)
        out["tgt"] = pad([e.tgt for e in batch], tgt_len)
        out["dec_in"] = pad([e.dec_in for e in batch], tgt_len)
    # Output id -> embedding id, for feeding a prediction back into the decoder.
    base = [vocab.id(t.lower()) for t in out_vocab.itos]
    rows = []
    for e in batch:
        extra = [vocab.id(t.lower()) for t in e.oovs]
        rows.append(base + extra + [UNK_ID] * (n_ext - len(extra)))
    out["ext_to_embed"] = torch.tensor(rows, dtype=torch.long, device=device)
    return out


def ids_to_tokens(ids: Sequence[int], out_vocab: Vocab, oovs: Sequence[str]) -> list[str]:
    tokens = []
    for i in ids:
        if i < len(out_vocab):
            tokens.append(out_vocab.itos[i])
        elif i - len(out_vocab) < len(oovs):
            tokens.append(oovs[i - len(out_vocab)])
        else:
            tokens.append(UNK)
    return tokens


# --------------------------------------------------------------------------- training


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    grad_clip: float = 5.0
    max_src_len: int = 512
    max_tgt_len: int = 200
    min_freq: int = 2
    out_min_freq: int = 3
    val_fraction: float = 0.05  # share of train databases held out to pick the best epoch
    patience: int = 6  # stop after this many epochs without a better validation score
    seed: int = 0
    emb_dim: int = 128
    hidden_dim: int = 256
    enc_layers: int = 1
    dropout: float = 0.3


def pick_device(name: str | None = None) -> str:
    torch = _torch()
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_by_database(items: list[Any], db_of, fraction: float, seed: int) -> tuple[list[Any], list[Any]]:
    """Hold out whole databases (as Spider's dev split does), roughly `fraction` of items."""
    dbs = sorted({db_of(x) for x in items})
    random.Random(seed).shuffle(dbs)
    target = fraction * len(items)
    held, count = set(), 0
    for db in dbs:
        if count >= target:
            break
        held.add(db)
        count += sum(1 for x in items if db_of(x) == db)
    return [x for x in items if db_of(x) not in held], [x for x in items if db_of(x) in held]


def _seq_match(pred: list[str], gold: list[str]) -> bool:
    return pred == gold


def train(
    examples: list[tuple[str, str, str, str]],
    config: TrainConfig,
    out_path: Path | str,
    device: str | None = None,
    log=print,
) -> dict[str, Any]:
    """Train on (db_id, question, schema_text, gold_sql) tuples; save the best checkpoint.

    The best epoch is the one with the highest exact token-sequence match on the held-out
    databases (ties broken by lower validation loss). Returns a summary dict.
    """
    torch = _torch()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = pick_device(device)

    rows = []
    for db_id, question, schema_text, sql in examples:
        src = source_tokens(question, schema_text, config.max_src_len)
        tgt = tokenize_sql(sql)[: config.max_tgt_len]
        rows.append((db_id, src, tgt))
    if config.val_fraction > 0:
        train_rows, val_rows = split_by_database(rows, lambda r: r[0], config.val_fraction, config.seed)
    else:
        train_rows, val_rows = rows, []

    vocab, out_vocab = build_vocabs(((s, t) for _, s, t in train_rows), config.min_freq, config.out_min_freq)
    train_enc = [encode(s, vocab, out_vocab, t) for _, s, t in train_rows]
    val_enc = [encode(s, vocab, out_vocab, t) for _, s, t in val_rows]
    val_gold = [t for _, _, t in val_rows]

    model_cfg = ModelConfig(
        vocab_size=len(vocab),
        out_vocab_size=len(out_vocab),
        emb_dim=config.emb_dim,
        hidden_dim=config.hidden_dim,
        enc_layers=config.enc_layers,
        dropout=config.dropout,
    )
    model = build_model(model_cfg).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=config.lr)
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"device {device}; {len(train_enc)} train / {len(val_enc)} validation examples; "
        f"vocab {len(vocab)}, output vocab {len(out_vocab)}; {n_params:,} parameters"
    )

    # Sort-ish batching: bucket by source length so padding stays small.
    def batches(data: list[Encoded], shuffle: bool):
        order = sorted(range(len(data)), key=lambda i: len(data[i].src))
        chunks = [order[i : i + config.batch_size] for i in range(0, len(order), config.batch_size)]
        if shuffle:
            random.shuffle(chunks)
        for chunk in chunks:
            yield [data[i] for i in chunk]

    def loss_of(batch) -> Any:
        logp = model(batch["src"], batch["src_ext"], batch["dec_in"], batch["n_ext"])
        return torch.nn.functional.nll_loss(
            logp.reshape(-1, logp.size(-1)), batch["tgt"].reshape(-1), ignore_index=PAD_ID
        )

    def validate() -> tuple[float, float]:
        if not val_enc:
            return float("nan"), float("nan")
        model.eval()
        total, n, hits = 0.0, 0, 0
        with torch.no_grad():
            for chunk_start in range(0, len(val_enc), config.batch_size):
                chunk = val_enc[chunk_start : chunk_start + config.batch_size]
                gold = val_gold[chunk_start : chunk_start + config.batch_size]
                batch = collate(chunk, out_vocab, vocab, device)
                total += float(loss_of(batch)) * len(chunk)
                n += len(chunk)
                preds = model.greedy(batch["src"], batch["src_ext"], batch["n_ext"], batch["ext_to_embed"], config.max_tgt_len)
                for ids, oovs, g in zip(preds, batch["oovs"], gold):
                    hits += _seq_match(ids_to_tokens(ids, out_vocab, oovs), g)
        model.train()
        return total / n, hits / n

    best = {"epoch": 0, "val_match": -1.0, "val_loss": math.inf}
    history = []
    stale = 0
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0
        t0 = time.time()
        for chunk in batches(train_enc, shuffle=True):
            batch = collate(chunk, out_vocab, vocab, device)
            loss = loss_of(batch)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()
            epoch_loss += float(loss) * len(chunk)
            seen += len(chunk)
        val_loss, val_match = validate()
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / seen,
            "val_loss": val_loss,
            "val_match": val_match,
            "seconds": round(time.time() - t0, 1),
        }
        history.append(record)
        improved = not val_enc or (val_match, -val_loss) > (best["val_match"], -best["val_loss"])
        log(
            f"epoch {epoch:>3}  train loss {record['train_loss']:.4f}  val loss {val_loss:.4f}  "
            f"val exact token match {val_match:.3f}  {record['seconds']}s" + ("  *best*" if improved else "")
        )
        if improved:
            best = {"epoch": epoch, "val_match": val_match, "val_loss": val_loss}
            stale = 0
            save_checkpoint(out_path, model, model_cfg, vocab, out_vocab, config, history, best)
        else:
            stale += 1
            if config.patience and stale >= config.patience:
                log(f"no improvement for {stale} epochs; stopping")
                break
    # keep the full history in the saved file even though weights are from the best epoch
    _update_history(out_path, history)
    return {"best": best, "history": history, "seconds": round(time.time() - started, 1), "device": device}


def save_checkpoint(path, model, model_cfg: ModelConfig, vocab: Vocab, out_vocab: Vocab, train_cfg: TrainConfig, history, best) -> None:
    torch = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "text2sql-bilstm-v1",
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "vocab": vocab.itos,
            "out_vocab": out_vocab.itos,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "history": history,
            "best": best,
        },
        path,
    )


def _update_history(path, history) -> None:
    torch = _torch()
    path = Path(path)
    if not path.is_file():
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    ckpt["history"] = history
    torch.save(ckpt, path)


# --------------------------------------------------------------------------- inference


def _vocab_from_list(itos: list[str]) -> Vocab:
    vocab = Vocab()
    for token in itos[len(SPECIALS) :]:
        vocab.add(token)
    return vocab


class BiLSTMTranslator:
    """Load a checkpoint and turn (question, schema text) into SQL."""

    def __init__(self, checkpoint: Path | str = DEFAULT_CHECKPOINT, device: str | None = None):
        torch = _torch()
        self.path = Path(checkpoint)
        if not self.path.is_file():
            raise FileNotFoundError(f"no BiLSTM checkpoint at {self.path}; train one with scripts/train_bilstm.py")
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "text2sql-bilstm-v1":
            raise ValueError(f"{self.path} is not a text2sql BiLSTM checkpoint")
        self.ckpt = ckpt
        self.device = pick_device(device)
        self.vocab = _vocab_from_list(ckpt["vocab"])
        self.out_vocab = _vocab_from_list(ckpt["out_vocab"])
        self.train_config = TrainConfig(**ckpt["train_config"])
        self.model = build_model(ModelConfig(**ckpt["model_config"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    def translate_batch(self, items: Sequence[tuple[str, str]]) -> list[str]:
        encoded = [
            encode(source_tokens(q, s, self.train_config.max_src_len), self.vocab, self.out_vocab) for q, s in items
        ]
        batch = collate(encoded, self.out_vocab, self.vocab, self.device)
        preds = self.model.greedy(
            batch["src"], batch["src_ext"], batch["n_ext"], batch["ext_to_embed"], self.train_config.max_tgt_len
        )
        return [detokenize_sql(ids_to_tokens(ids, self.out_vocab, oovs)) for ids, oovs in zip(preds, batch["oovs"])]

    def translate(self, question: str, schema_text: str) -> str:
        return self.translate_batch([(question, schema_text)])[0]

    def sha256(self) -> str:
        digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class BiLSTMBackend:
    """The backend shape text2sql.inference.run_inference expects."""

    name = "bilstm"
    prompt_version = "bilstm_question_sep_schema_v1"
    schema_format_version = "serialize_schema_v1"

    def __init__(self, checkpoint: Path | str = DEFAULT_CHECKPOINT, device: str | None = None):
        self.translator = BiLSTMTranslator(checkpoint, device)
        self.decoding = {
            "type": "greedy",
            "max_src_tokens": self.translator.train_config.max_src_len,
            "max_tgt_tokens": self.translator.train_config.max_tgt_len,
        }

    def build_prompt(self, entry: dict[str, Any], question: str) -> tuple[str, str]:
        from text2sql.schema_serializer import serialize_schema

        return question, serialize_schema(entry)

    def generate(self, prompt: tuple[str, str]) -> str:
        return self.translator.translate(*prompt)

    def model_string(self) -> str:
        t = self.translator
        best = t.ckpt.get("best", {})
        return (
            f"BiLSTM seq2seq + attention + copy ({t.path.as_posix()}, sha256 {t.sha256()[:12]}, "
            f"{t.n_params():,} parameters, best epoch {best.get('epoch', '?')})"
        )

    def notes(self) -> str:
        torch = _torch()
        t = self.translator
        best = t.ckpt.get("best", {})
        gpu = f" ({torch.cuda.get_device_name(0)})" if t.device == "cuda" else ""
        return (
            f"device: {t.device}{gpu}; torch {torch.__version__}; trained on Spider train "
            f"(held-out validation exact token match {best.get('val_match', float('nan')):.3f}); "
            f"train config {json.dumps(asdict(t.train_config), sort_keys=True)}"
        )
