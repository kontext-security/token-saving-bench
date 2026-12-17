"""SWE-Pruner inference, vendored from Ayanami1314/swe-pruner@96171b5 (MIT, see LICENSE).

Minimal subset of swe-pruner/src/swe_pruner/{model_structure,swepruner,prune_wrapper}.py
for line-level pruning with the released checkpoint. Changes (also listed in SOURCE.json):
- the checkpoint loads into these classes from a local pinned directory with the pinned
  Qwen3-Reranker-0.6B config: no Hub access, no AutoModel, no trust_remote_code;
- precision 'fp32' (default) computes in float32 on the checkpoint weights rounded to
  bfloat16, as the authors' loader casts them; 'upstream' keeps their bfloat16 weights
  and float16 autocast (CUDA only); 'bf16' runs the backbone in bfloat16 on CPU;
- pad=False (default) feeds each chunk unpadded, without the then all-ones attention
  mask and without fusion attention weights; pad=True right-pads to 8192 tokens and
  calls both exactly as the authors do. Causal attention and the fusion key mask make
  padding inert;
- the backbone runs with use_cache=False; training-only code (CRF loss and Viterbi,
  ffn/simple heads, save hooks) is omitted.
Prompt format, chunking, token and line scoring, merging and rendering are unchanged.
Line-level helpers import without torch so they can be tested offline.
"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None

MAX_LENGTH = 8192
MIN_CODE_TOKENS = 100
INSTRUCTION = "Given a query, judge if the document(code) is related to query."
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# fp32: served default. bf16: CPU low-precision check (bfloat16 backbone compute, float32
# fusion/head). upstream: the authors' bf16 weights with float16 autocast (CUDA only).
PRECISIONS = ("fp32", "bf16", "upstream")
# Released checkpoint config (code-pruner config.json).
ARCHITECTURE = dict(bottleneck=256, dropout=0.4, num_fusion_layers=1, num_heads=8,
                    early_layer_ratio=0.25, middle_layer_ratio=0.5)


def format_instruction(instruction: Optional[str], query: str) -> str:
    """Format instruction and query (LLM style)."""
    if instruction is None:
        instruction = "Given a web search query, retrieve relevant passages that answer the query"
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "


def estimate_token_count(text: str, tokenizer) -> int:
    enc = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    return len(enc["input_ids"])


def split_code_into_chunks(code: str, tokenizer, chunk_max_tokens: int,
                           overlap_tokens: int = 50) -> List[Tuple[str, int, int]]:
    """Split code into overlapping chunks by token count: (chunk_text, start_char, end_char)."""
    if not code:
        return []
    code_enc = tokenizer(code, add_special_tokens=False, return_attention_mask=False,
                         return_offsets_mapping=True)
    total_tokens = len(code_enc["input_ids"])
    offsets = code_enc["offset_mapping"]
    if total_tokens <= chunk_max_tokens:
        return [(code, 0, len(code))]
    if chunk_max_tokens < overlap_tokens:
        overlap_tokens = 0
    chunks = []
    stride = chunk_max_tokens - overlap_tokens
    if stride <= 0:
        raise ValueError(f"Invalid configuration: stride={stride} "
                         f"(chunk_max_tokens={chunk_max_tokens}, overlap_tokens={overlap_tokens})")
    start_token_idx = 0
    while start_token_idx < total_tokens:
        end_token_idx = min(start_token_idx + chunk_max_tokens, total_tokens)
        start_char = offsets[start_token_idx][0] if start_token_idx < len(offsets) else 0
        if end_token_idx <= len(offsets):
            end_char = offsets[end_token_idx - 1][1]
        else:
            end_char = len(code)
        chunks.append((code[start_char:end_char], start_char, end_char))
        if end_token_idx >= total_tokens:
            break
        start_token_idx += stride
    return chunks


def build_input_for_llm(query: str, code: str, tokenizer, max_length: int = MAX_LENGTH,
                        instruction: Optional[str] = None, pad: bool = False) -> Dict:
    """Token ids for one chunk; pad=True right-pads to max_length as the authors do."""
    query_ids = tokenizer(format_instruction(instruction, query), add_special_tokens=False,
                          truncation=False, return_attention_mask=False)["input_ids"]
    code_enc = tokenizer(code, add_special_tokens=False, truncation=False,
                         return_attention_mask=False, return_offsets_mapping=True)
    code_ids = code_enc["input_ids"]
    prefix_tokens = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(SUFFIX, add_special_tokens=False)
    available_length = max_length - len(prefix_tokens) - len(suffix_tokens)
    query_len = len(query_ids)
    if query_len + len(code_ids) > available_length:
        truncate_to = available_length - query_len
        code_ids = code_ids[:truncate_to]
        code_offsets = code_enc["offset_mapping"][:truncate_to]
    else:
        code_offsets = code_enc["offset_mapping"]
    input_ids = prefix_tokens + query_ids + code_ids + suffix_tokens
    real_len = len(input_ids)
    attention_mask = [1] * real_len
    if pad:
        pad_len = max_length - real_len
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len
    doc_start = len(prefix_tokens) + query_len
    return {"input_ids": input_ids, "attention_mask": attention_mask, "doc_start": doc_start,
            "doc_end": doc_start + len(code_ids), "code_offsets": code_offsets, "code_len": len(code_ids)}


def aggregate_token_scores_to_lines(code: str, token_scores: List[Tuple[str, float]],
                                    token_offsets: List[Tuple[int, int]]) -> Dict[int, float]:
    """Mean character-weighted token score per 1-indexed line; uncovered lines are absent."""
    line_scores_dict: Dict[int, float] = {}
    char_to_score: Dict[int, float] = {}
    for (token_str, score), (start, end) in zip(token_scores, token_offsets):
        score = max(0.0, min(1.0, float(score)))
        start = max(0, min(start, len(code)))
        end = max(0, min(end, len(code)))
        for pos in range(start, end):
            char_to_score[pos] = score
    lines = code.splitlines(keepends=False)
    current_pos = 0
    for line_num, line_text in enumerate(lines, start=1):
        line_start = current_pos
        line_end = current_pos + len(line_text)
        line_scores = [char_to_score[pos] for pos in range(line_start, line_end) if pos in char_to_score]
        if line_scores:
            line_scores_dict[line_num] = float(sum(line_scores) / len(line_scores))
        current_pos = line_end + 1
    return line_scores_dict


def prune_code_lines(code: str, line_scores: Dict[int, float], threshold: float,
                     always_keep_first_frags: bool = False) -> Tuple[str, List[int]]:
    """Keep lines scoring >= threshold, refill one-line gaps, render dropped runs."""
    lines = code.splitlines()
    kept_lines = []
    num_first_frags = 1 if always_keep_first_frags else 0
    for line_num in range(1, len(lines) + 1):
        if line_num <= num_first_frags or (line_num in line_scores and line_scores[line_num] >= threshold):
            kept_lines.append(line_num)
    kept_code_lines = []
    extra_kept_lines = []
    for idx, k in enumerate(kept_lines):
        if idx > 0 and k - kept_lines[idx - 1] == 2:
            extra_kept_lines.append(k - 1)
    kept_lines.extend(extra_kept_lines)
    kept_lines = sorted(kept_lines)
    filtered_lines_cnt = 0
    filtered_char_cnt = 0
    s_format = "(filtered {} lines)"
    for line in range(1, len(lines) + 1):
        if lines[line - 1].strip() == "":
            filtered_lines_cnt += 1
            continue
        if line not in kept_lines:
            filtered_lines_cnt += 1
            filtered_char_cnt += len(lines[line - 1])
        else:
            if filtered_lines_cnt > 0:
                if filtered_char_cnt > len(s_format.format(0)):
                    kept_code_lines.append(s_format.format(filtered_lines_cnt))
                else:
                    for j in range(filtered_lines_cnt, 0, -1):
                        kept_code_lines.append(lines[line - j - 1])
                filtered_lines_cnt = 0
                filtered_char_cnt = 0
            kept_code_lines.append(lines[line - 1])
    if filtered_lines_cnt > 0:
        kept_code_lines.append(s_format.format(filtered_lines_cnt))
    return "\n".join(kept_code_lines), kept_lines


def merge_token_scores_from_chunks(code: str, chunk_results) -> Tuple[List[Tuple[str, float]], List[Tuple[int, int]]]:
    """Average overlapping chunk token scores by absolute character span."""
    if not chunk_results:
        return [], []
    position_to_scores = defaultdict(list)
    for token_scores, offsets, start_char, _ in chunk_results:
        for idx in range(min(len(token_scores), len(offsets))):
            token_str, score = token_scores[idx]
            abs_start, abs_end = start_char + offsets[idx][0], start_char + offsets[idx][1]
            if abs_start >= len(code) or abs_end > len(code) or abs_start < 0:
                continue
            position_to_scores[(abs_start, abs_end)].append((token_str, float(score)))
    merged_token_scores, merged_offsets = [], []
    for span in sorted(position_to_scores):
        pairs = position_to_scores[span]
        merged_token_scores.append((pairs[0][0], sum(score for _, score in pairs) / len(pairs)))
        merged_offsets.append(span)
    return merged_token_scores, merged_offsets


class LinePruner:
    """The authors' SwePrunerForCodePruning.prune around any chunk scorer.

    score_chunk(query, chunk, pad) returns (chunk_score, [(token_str, keep_prob)], offsets).
    """
    def __init__(self, tokenizer, score_chunk, pad=False):
        self.tokenizer, self.score_chunk, self.pad = tokenizer, score_chunk, pad

    def prune(self, request: Dict, pad: Optional[bool] = None) -> Dict:
        pad = self.pad if pad is None else pad
        query, code = request["query"], request["code"]
        threshold = float(request.get("threshold", 0.5))
        always_keep_first_frags = bool(request.get("always_keep_first_frags", False))
        query_tokens = estimate_token_count(format_instruction(None, query), self.tokenizer)
        code_tokens = estimate_token_count(code, self.tokenizer)
        prefix_tokens = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        suffix_tokens = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        code_max_tokens = MAX_LENGTH - len(prefix_tokens) - len(suffix_tokens) - query_tokens
        if code_max_tokens < MIN_CODE_TOKENS:
            return {"score": 0.0, "pruned_code": code, "token_scores": [],
                    "kept_frags": list(range(1, len(code.splitlines()) + 1)),
                    "origin_token_cnt": code_tokens, "left_token_cnt": code_tokens, "model_input_token_cnt": 0,
                    "error_msg": ("Query too long, insufficient space for code processing. "
                                  f"Available code tokens: {code_max_tokens}, minimum required: {MIN_CODE_TOKENS}."),
                    "chunks": 0}
        if code_tokens > code_max_tokens:
            chunks = split_code_into_chunks(code, self.tokenizer, chunk_max_tokens=code_max_tokens,
                                            overlap_tokens=int(request.get("chunk_overlap_tokens", 50)))
            chunk_scores, chunk_results = [], []
            for chunk_text, start_char, end_char in chunks:
                chunk_score, token_scores, offsets = self.score_chunk(query, chunk_text, pad)
                chunk_scores.append(chunk_score)
                chunk_results.append((token_scores, offsets, start_char, end_char))
            predicted_score = max(chunk_scores) if chunk_scores else 0.0
            code_token_scores, code_token_offsets = merge_token_scores_from_chunks(code, chunk_results)
        else:
            chunks = [(code, 0, len(code))]
            predicted_score, code_token_scores, code_token_offsets = self.score_chunk(query, code, pad)
        line_scores = aggregate_token_scores_to_lines(code, code_token_scores, code_token_offsets)
        pruned_code, kept_frags = prune_code_lines(code, line_scores, threshold, always_keep_first_frags)
        return {"score": predicted_score, "pruned_code": pruned_code,
                "token_scores": [[token, score] for token, score in code_token_scores],
                "kept_frags": kept_frags, "origin_token_cnt": code_tokens,
                "left_token_cnt": estimate_token_count(pruned_code, self.tokenizer),
                "model_input_token_cnt": query_tokens + code_tokens + len(prefix_tokens) + len(suffix_tokens),
                "error_msg": None, "chunks": len(chunks), "line_scores": line_scores}


if torch is not None:
    class CRFLayer(nn.Module):
        """Trained CRF transitions; kept for the state dict, unused by inference."""
        def __init__(self, num_tags: int = 2):
            super().__init__()
            self.num_tags = num_tags
            self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
            self.start_transitions = nn.Parameter(torch.zeros(num_tags))
            self.end_transitions = nn.Parameter(torch.zeros(num_tags))

    class CRFCompressionHead(nn.Module):
        def __init__(self, input_dim: int, bottleneck: int = 256, dropout: float = 0.1):
            super().__init__()
            self.feature_extractor = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, bottleneck, dtype=torch.float32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck, 2, dtype=torch.float32),
            )
            self.crf = CRFLayer(num_tags=2)

        def forward(self, x):
            return self.feature_extractor(x)  # [B, L, 2]

    class TokenScorer(nn.Module):
        """The authors' TokenScorer with multi-layer fusion and the CRF compression head."""
        def __init__(self, backbone, token_yes_id, token_no_id, bottleneck=256, dropout=0.4,
                     num_fusion_layers=1, num_heads=8, early_layer_ratio=0.25, middle_layer_ratio=0.5):
            super().__init__()
            self.backbone = backbone
            self.use_multi_layer_fusion = True
            hidden_size = backbone.config.hidden_size
            num_layers = backbone.config.num_hidden_layers
            self.early_layer_idx = max(1, int(num_layers * early_layer_ratio))
            self.middle_layer_idx = max(1, int(num_layers * middle_layer_ratio))
            self.final_layer_idx = num_layers
            self.fused_hidden_size = hidden_size * 3
            self.embedding_layer = backbone.get_input_embeddings()
            self.token_yes_id, self.token_no_id = token_yes_id, token_no_id
            self.is_llm = True
            self.dropout = nn.Dropout(dropout)
            self.num_fusion_layers, self.num_heads = num_fusion_layers, num_heads
            self.fusion_layers = nn.ModuleList([
                nn.MultiheadAttention(embed_dim=self.fused_hidden_size, num_heads=num_heads, batch_first=True)
                for _ in range(num_fusion_layers)])
            self.fusion_norms = nn.ModuleList([nn.LayerNorm(self.fused_hidden_size)
                                               for _ in range(num_fusion_layers)])
            self.compression_head_type = "crf"
            self.compression_head = CRFCompressionHead(self.fused_hidden_size, bottleneck, dropout)

        def forward(self, input_ids, attention_mask):
            # Unpadded input: an all-ones mask only forces slow masked attention kernels
            # on CPU (about 7x at 8k tokens), and attention weights are never used.
            padded = bool((attention_mask == 0).any())
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask if padded else None,
                                    output_hidden_states=True, return_dict=True, use_cache=False)
            hidden = outputs.hidden_states
            h = torch.cat([hidden[self.early_layer_idx].float(), hidden[self.middle_layer_idx].float(),
                           hidden[self.final_layer_idx].float()], dim=-1)
            key_padding_mask = (attention_mask == 0).to(h.device)
            for attn_layer, norm_layer in zip(self.fusion_layers, self.fusion_norms):
                if padded:
                    attn_output, _ = attn_layer(h, h, h, key_padding_mask=key_padding_mask)
                else:
                    attn_output, _ = attn_layer(h, h, h, need_weights=False)
                h = norm_layer(attn_output + h)
            token_emissions = self.compression_head(self.dropout(h))
            token_logits = token_emissions[:, :, 1] - token_emissions[:, :, 0]  # [B, L]
            last_hidden = outputs.last_hidden_state.float()
            last_token = torch.clamp(attention_mask.sum(dim=1) - 1, min=0)
            scoring = last_hidden[torch.arange(last_hidden.size(0)), last_token]
            logits = torch.matmul(scoring, self.embedding_layer.weight.float().T)
            stacked = torch.stack([logits[:, self.token_no_id], logits[:, self.token_yes_id]], dim=1)
            return token_logits, F.log_softmax(stacked, dim=1)[:, 1]


def load(model_dir, base_config, precision="fp32", pad=False, device="cpu", attn="sdpa"):
    """Load the pinned checkpoint from local files only; return a LinePruner."""
    if torch is None:
        raise RuntimeError("torch is required to load the SWE-Pruner model")
    if precision not in PRECISIONS:
        raise ValueError("precision must be one of %s" % ", ".join(PRECISIONS))
    device = torch.device(device)
    if precision == "upstream" and device.type != "cuda":
        # On CPU the authors' float16 autocast leaves LayerNorm with bfloat16 weights on
        # float32 inputs and fails; their numerics exist only on CUDA.
        raise ValueError("precision 'upstream' (bf16 weights, fp16 autocast) requires CUDA")
    from safetensors.torch import load_file
    from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3Model
    model_dir = Path(model_dir)
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
    config = Qwen3Config.from_dict(json.loads(Path(base_config).read_text()), attn_implementation=attn)
    scorer = TokenScorer(Qwen3Model(config), tokenizer.convert_tokens_to_ids("yes"),
                         tokenizer.convert_tokens_to_ids("no"), **ARCHITECTURE)
    state = {key[len("model."):]: value for key, value in load_file(str(model_dir / "model.safetensors")).items()}
    missing, unexpected = scorer.load_state_dict(state, strict=False)
    if set(missing) != {"embedding_layer.weight"} or unexpected:
        raise RuntimeError("Checkpoint keys differ from the vendored model: missing=%s unexpected=%s"
                           % (sorted(missing), sorted(unexpected)))
    # The authors' loader casts the whole model to config.torch_dtype (bfloat16).
    scorer.to(dtype=torch.bfloat16)
    if precision == "fp32":
        scorer.to(dtype=torch.float32)
    elif precision == "bf16":
        for module in (scorer.fusion_layers, scorer.fusion_norms, scorer.compression_head):
            module.to(dtype=torch.float32)
    if precision != "upstream":
        fastpath = getattr(getattr(torch.backends, "mha", None), "set_fastpath_enabled", None)
        if fastpath is not None:
            fastpath(False)  # same MultiheadAttention path as under autocast
    scorer.to(device).eval()

    def score_chunk(query, code_chunk, chunk_pad):
        inputs = build_input_for_llm(query, code_chunk, tokenizer, max_length=MAX_LENGTH,
                                     instruction=INSTRUCTION, pad=chunk_pad)
        input_ids = torch.tensor([inputs["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.tensor([inputs["attention_mask"]], dtype=torch.long, device=device)
        with torch.no_grad():
            if precision == "upstream":
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
                    token_logits, score_logits = scorer(input_ids, attention_mask)
            else:
                token_logits, score_logits = scorer(input_ids, attention_mask)
            token_logits, score_logits = token_logits.float(), score_logits.float()
        chunk_score = float(torch.exp(score_logits.squeeze(0).cpu()).item())
        probs = torch.sigmoid(token_logits.squeeze(0).cpu())
        doc_start, doc_end = inputs["doc_start"], inputs["doc_end"]
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][doc_start:doc_end])
        scores = probs[doc_start:doc_end].tolist()
        return chunk_score, list(zip(tokens, scores)), inputs["code_offsets"]

    pruner = LinePruner(tokenizer, score_chunk, pad=pad)
    pruner.model, pruner.precision, pruner.device = scorer, precision, str(device)
    return pruner
