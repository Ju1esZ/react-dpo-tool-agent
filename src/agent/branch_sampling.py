"""Sample alternative continuations inside a JSON action field."""

import re

from .protocol import Generation, parse_turn


def first_divergence(chosen: list[int], rejected: list[int]) -> int:
    index = next((i for i, (a, b) in enumerate(zip(chosen, rejected)) if a != b), None)
    if index is None:
        raise ValueError("Both sampled actions must contain a token at their first divergence.")
    return index


def field_locations(tokenizer, generation: Generation, field: str, *, action: str | None = None,
                    limit_chars: int | None = None) -> tuple[list[int], int]:
    pattern = re.compile(r'"' + field + r'"\s*:\s*"((?:[^"\\]|\\.)*)"')
    match = pattern.search(generation.text)
    if not match or generation.stop_reason != "eos":
        return [], 0
    start, end = match.span(1)
    try:
        parsed = parse_turn(generation.text)
    except (ValueError, RecursionError):
        return [], 0
    expected = action or ("finish" if field == "answer" else "retriever")
    if parsed.get("action") != expected:
        return [], 0
    if limit_chars is not None:
        end = min(end, start + limit_chars)
    positions = []
    for i in range(1, len(generation.token_ids)):
        prefix = tokenizer.decode(generation.token_ids[:i], clean_up_tokenization_spaces=False)
        if start <= len(prefix) <= end and generation.text.startswith(prefix):
            positions.append(i)
        if len(prefix) > end + 4:
            break
    return positions, start


def candidate_paths(generate, prompt_ids, drafts, positions, starts, temperature, k):
    torch = generate.torch
    tokenizer = generate.tokenizer
    special_tokens = set(tokenizer.all_special_ids)
    sequences = [prompt + draft.token_ids for prompt, draft in zip(prompt_ids, drafts, strict=True)]
    inputs = tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt").to(generate.device)
    width = inputs["input_ids"].shape[1]
    # With left padding, this is the logit immediately before action token i.
    columns = sorted({width - len(draft.token_ids) + i - 1
                      for draft, indexes in zip(drafts, positions, strict=True) for i in indexes})
    if not columns:
        return [[[] for _ in range(k)] for _ in drafts]
    column_index = {column: i for i, column in enumerate(columns)}
    with torch.inference_mode():
        head = generate.model(
            **inputs, position_ids=(inputs.attention_mask.cumsum(dim=1) - 1).clamp_min(0),
            use_cache=False, logits_to_keep=torch.tensor(columns, device=generate.device),
        ).logits
        values, indices = head.topk(32, dim=-1)
    ids = indices.tolist()
    scores = values.float().tolist()
    paths = []
    for row, (draft, indexes, start) in enumerate(zip(drafts, positions, starts, strict=True)):
        alternatives = []
        seen = set()
        for i in indexes:
            column = column_index[width - len(draft.token_ids) + i - 1]
            best = scores[row][column][0]
            greedy = tokenizer.decode(draft.token_ids[:i + 1], clean_up_tokenization_spaces=False)
            greedy_value = greedy[start:].strip().casefold()
            for token_id, logit in zip(ids[row][column], scores[row][column], strict=True):
                if token_id == draft.token_ids[i] or token_id in special_tokens:
                    continue
                following = tokenizer.decode(draft.token_ids[:i] + [token_id], clean_up_tokenization_spaces=False)
                value = following[start:].strip().casefold()
                if value == greedy_value or value in seen or "\ufffd" in value:
                    continue
                if not re.search(r"\w", value) or not re.fullmatch(r'(?:[^"\\]|\\.)*(?:"\s*[,}]?)?', value):
                    continue
                if value.rstrip(".,!?;:'\" ") == greedy_value.rstrip(".,!?;:'\" "):
                    continue
                alternatives.append((i, token_id, (logit - best) / temperature))
                seen.add(value)
        if not alternatives:
            paths.append([[*draft.token_ids[:indexes[0]]] if indexes else [] for _ in range(k)])
            continue
        weights = torch.tensor([score for _, _, score in alternatives], device=generate.device).softmax(0)
        draws = torch.multinomial(weights, min(k - 1, len(alternatives)), replacement=False).tolist()
        anchor = alternatives[draws[0]][0]
        variants = [draft.token_ids[:anchor]]
        variants.extend(draft.token_ids[:alternatives[j][0]] + [alternatives[j][1]] for j in draws)
        variants.extend(draft.token_ids[:anchor] for _ in range(k - len(variants)))
        paths.append(variants)
    return paths


def branch_json_actions(generate, conversations, drafts, field: str | None, temperature: float, k: int, *,
                        action: str | None = None, limit_chars: int | None = None,
                        top_p: float = 0.9, top_k: int = 20):
    if not conversations:
        return []
    tokenizer = generate.tokenizer
    prompt_ids = tokenizer.apply_chat_template(conversations, enable_thinking=False, add_generation_prompt=True,
                                               tokenize=True)
    if field is None:
        paths = [[[] for _ in range(k)] for _ in conversations]
    else:
        positions, starts = zip(*(field_locations(tokenizer, draft, field, action=action, limit_chars=limit_chars)
                                  for draft in drafts), strict=True)
        paths = candidate_paths(generate, prompt_ids, drafts, positions, starts, temperature, k)
    return continue_action_paths(generate, prompt_ids, paths, temperature, k, top_p=top_p, top_k=top_k)


def continue_action_paths(generate, prompt_ids, paths, temperature: float, k: int, *, top_p: float, top_k: int):
    """Continue K branches per unchanged prompt from explicitly recorded action prefixes."""
    if not paths:
        return []
    if any(len(family) != k for family in paths):
        raise ValueError("Expected the same number of alternative action paths for each prompt.")
    flat_paths = [path for family in paths for path in family]
    padded = generate.tokenizer.pad(
        {"input_ids": [prompt + path for prompt, family in zip(prompt_ids, paths, strict=True) for path in family]},
        padding=True, return_tensors="pt",
    ).to(generate.device)
    width = padded["input_ids"].shape[1]
    budget = generate.config.max_new_tokens
    options = ({"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}
               if temperature > 0 else {"do_sample": False})
    with generate.torch.inference_mode():
        continuations = generate.model.generate(
            **padded, generation_config=generate.config, use_model_defaults=False,
            max_new_tokens=budget - min(map(len, flat_paths)), **options,
        )[:, width:].tolist()
    generations = generate.decode_actions([(path + continuation)[:budget]
                                           for path, continuation in zip(flat_paths, continuations, strict=True)])
    return [generations[i:i + k] for i in range(0, len(generations), k)]
