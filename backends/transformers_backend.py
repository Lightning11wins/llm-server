"""
HuggingFace transformers backend. Loads a standard HF model directory (config.json,
tokenizer files, safetensors weights) with device_map="auto".

model.json:
    {"backend": "transformers"}
    {"backend": "transformers", "quantize": "8bit"}   # linear layers in int8, via bitsandbytes

Chat requests are rendered with the tokenizer's `apply_chat_template`; models whose
tokenizer has no chat template (e.g. GPT-2) accept raw prompts only. Reasoning and
tool calls are not parsed out of the output on this backend: whatever the model
prints is streamed as `token` events.

Scoring needs a fast tokenizer (for character offsets). Text longer than the model's
context is scored in overlapping windows, each starting with the full context.
"""
import gc
import threading
from typing import Any, Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from . import Backend, GenEvent, GenParams, Message, ModelConfigError, ScoreError, TemplateError

QUANTIZATIONS = {"8bit": dict(load_in_8bit=True)}  # model.json "quantize" value -> BitsAndBytesConfig arguments
STREAMER_TIMEOUT = 60  # seconds to wait for the next token before giving up
SCORE_CHUNK      = 512  # tokens per forward pass when scoring; bounds the memory held by one pass's logits
MIN_SCORE_WINDOW = 256  # fewest text tokens a scoring window must leave room for after the context


# Ends generation at the next token once `event` is set, so unload() can stop a running generate.
class _StopOnEvent(StoppingCriteria):
	def __init__(self, event: threading.Event) -> None:
		self.event = event

	def __call__(self, input_ids, scores, **kwargs) -> torch.BoolTensor:
		return torch.full((input_ids.shape[0],), self.event.is_set(), device=input_ids.device, dtype=torch.bool)  # type: ignore[return-value]


# Runs model.generate on a thread and keeps its output, so the caller can inspect how it ended.
def _generate_into(result: dict[str, Any], model: PreTrainedModel, kwargs: dict[str, Any]) -> None:
	try:
		result["ids"] = model.generate(**kwargs)
	except BaseException as e:  # surfaced by the streamer's timeout otherwise; keep the real cause
		result["error"] = e
		raise


# Runs the forward passes for score() on a thread. Each window is (token ids, index of its first scored
# token). Appends one (logprob, entropy, top ids, top logprobs) tuple per scored token to result["stats"].
def _score_into(result: dict[str, Any], model: PreTrainedModel, stop: threading.Event,
				windows: list[tuple[list[int], int]], top_k: int) -> None:
	stats: list[tuple[float, float, list[int], list[float]]] = []
	try:
		with torch.inference_mode():
			for window, first in windows:
				past = None
				for a in range(0, len(window), SCORE_CHUNK):
					if stop.is_set():
						return
					chunk = window[a:a + SCORE_CHUNK]
					out = model(input_ids=torch.tensor([chunk], device=model.device), past_key_values=past, use_cache=True)
					past = out.past_key_values
					# logits[j] predicts window[a + j + 1]; keep the rows whose target is scored.
					j0 = max(0, first - a - 1)
					j1 = min(len(chunk), len(window) - a - 1)
					if j0 >= j1:
						continue
					logp = torch.log_softmax(out.logits[0, j0:j1].float(), dim=-1)
					targets = torch.tensor(window[a + j0 + 1:a + j1 + 1], device=logp.device)
					logprobs = logp.gather(1, targets[:, None])[:, 0].tolist()
					entropies = (-(logp.exp() * logp).sum(dim=-1)).tolist()
					if top_k:
						top_lps, top_ids = logp.topk(top_k, dim=-1)
						tops = zip(top_ids.tolist(), top_lps.tolist())
					else:
						tops = (([], []) for _ in logprobs)
					stats.extend((lp, ent, ids, lps) for lp, ent, (ids, lps) in zip(logprobs, entropies, tops))
					del out, logp
		result["stats"] = stats
	except BaseException as e:
		result["error"] = e
		raise


class TransformersBackend(Backend):
	model: PreTrainedModel | None = None
	tokenizer: PreTrainedTokenizerBase | None = None
	def __init__(self, *args, **kwargs) -> None:
		super().__init__(*args, **kwargs)
		self._stop = threading.Event()
		self._lock = threading.Lock()  # guards _threads and the start-vs-unload decision
		self._threads: set[threading.Thread] = set()  # generate and score threads that may still be running

		self.quantize = self.config.get("quantize")
		if self.quantize is not None and self.quantize not in QUANTIZATIONS:
			raise ModelConfigError(f"'quantize' must be one of {', '.join(map(repr, QUANTIZATIONS))}, not {self.quantize!r}")

	def load(self) -> None:
		path = str(self.model_dir)
		tok = AutoTokenizer.from_pretrained(path)
		if tok.pad_token_id is None:
			tok.pad_token_id = tok.eos_token_id
		self.tokenizer = tok
		quantization = BitsAndBytesConfig(**QUANTIZATIONS[self.quantize]) if self.quantize else None
		self.model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype="auto",
														  quantization_config=quantization)

	def unload(self) -> None:
		# Generate and score threads hold references to the model, so nothing is freed until they all exit.
		# Stop them at their next token and wait, so the VRAM is actually returned before we report
		# done. The event is set before taking the lock, so no new thread can start after the snapshot.
		self._stop.set()
		with self._lock:
			threads = list(self._threads)
		for thread in threads:
			thread.join()
		self._threads.clear()
		self.model = None
		self.tokenizer = None
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()

	def has_chat_template(self) -> bool:
		return self.tokenizer is not None and self.tokenizer.chat_template is not None

	def context_length(self) -> int | None:
		if self.model is None:
			return None
		n = getattr(self.model.config, "max_position_embeddings", None)
		return n if isinstance(n, int) else None

	def render_template(self, messages: list[Message], tools: list[dict[str, Any]] | None, template_args: dict[str, Any]) -> str:
		tok = self.tokenizer
		assert tok is not None, "render_template() called before load()"
		if tok.chat_template is None:
			raise TemplateError("model has no chat template; send a raw 'prompt' instead of 'messages'")
		try:
			prompt = tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True,
											 tokenize=False, **template_args)
		except Exception as e:  # jinja errors, missing keys, bad roles: all client-side problems
			raise TemplateError(f"chat template rejected the request: {e}")
		assert isinstance(prompt, str)
		return prompt

	# Start a thread that uses the model, unless unload() has begun; unload() waits for it to exit.
	def _start(self, thread: threading.Thread) -> None:
		with self._lock:
			if self._stop.is_set():
				raise RuntimeError("model unloaded")
			self._threads = {t for t in self._threads if t.is_alive()}
			self._threads.add(thread)
			thread.start()

	def score(self, context: str, text: str, top_k: int) -> dict[str, Any]:
		model, tok = self.model, self.tokenizer
		assert model is not None and tok is not None, "score() called before load()"
		if not tok.is_fast:
			raise ScoreError("model has no fast tokenizer, which scoring needs for character offsets")
		start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
		if start_id is None:
			raise ScoreError("model has neither a BOS nor an EOS token to start the text from")
		limit = self.context_length()
		if limit is None:
			raise ScoreError("model's context length is unknown")

		# The start token marks a new document, so even the first token of the text gets a prediction.
		prefix = [start_id] + (tok(context, add_special_tokens=False)["input_ids"] if context else [])
		enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
		ids, offsets = enc["input_ids"], enc["offset_mapping"]
		budget = limit - len(prefix)
		if budget < MIN_SCORE_WINDOW:
			raise ScoreError(f"context is {len(prefix) - 1} tokens, leaving {budget} of the model's {limit} for the text; "
							 f"at least {MIN_SCORE_WINDOW} are needed")

		# Each window after the first repeats the half budget of text before it, so no token is scored cold.
		windows: list[tuple[list[int], int]] = []
		scored = 0
		while scored < len(ids):
			left = 0 if scored == 0 else scored - budget // 2
			end = min(len(ids), left + budget)
			windows.append((prefix + ids[left:end], len(prefix) + scored - left))
			scored = end

		result: dict[str, Any] = {}
		thread = threading.Thread(target=_score_into, args=(result, model, self._stop, windows, top_k), daemon=True)
		self._start(thread)
		del model  # unload() frees the weights once the thread exits; this frame must not keep them alive
		thread.join()
		if self._stop.is_set():
			raise RuntimeError("model unloaded")
		if "error" in result:
			raise RuntimeError(f"scoring failed: {result['error']}")

		decoded: dict[int, str] = {}
		def piece(token_id: int) -> str:
			if token_id not in decoded:
				decoded[token_id] = tok.decode([token_id])
			return decoded[token_id]

		tokens = [{"start": start, "end": end, "logprob": round(lp, 4), "entropy": round(ent, 4),
				   "top": [{"text": piece(i), "logprob": round(l, 4)} for i, l in zip(top_ids, top_lps)]}
				  for (start, end), (lp, ent, top_ids, top_lps) in zip(offsets, result["stats"], strict=True)]
		return {"tokens": tokens, "usage": {"context_tokens": len(prefix) - 1, "text_tokens": len(ids), "context_length": limit}}

	def generate(self, params: GenParams) -> Iterator[GenEvent]:
		model, tok = self.model, self.tokenizer
		assert model is not None and tok is not None, "generate() called before load()"

		# A rendered template already carries the model's BOS token; adding another degrades output.
		prompt = params.prompt if params.messages is None else self.render_template(params.messages, params.tools, params.template_args)
		inputs = tok(prompt, return_tensors="pt", add_special_tokens=params.messages is None).to(model.device)
		prompt_tokens = int(inputs["input_ids"].shape[1])
		eos_ids = model.generation_config.eos_token_id
		eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) - {None}
		if tok.eos_token_id is not None:
			eos_ids.add(tok.eos_token_id)

		streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=STREAMER_TIMEOUT)  # type: ignore[arg-type]
		kwargs: dict[str, Any] = dict(**inputs, streamer=streamer, max_new_tokens=params.max_tokens,
									  temperature=params.temperature, top_p=params.top_p,
									  repetition_penalty=params.repetition_penalty, do_sample=True,
									  stopping_criteria=StoppingCriteriaList([_StopOnEvent(self._stop)]))
		if params.stop:
			kwargs.update(stop_strings=params.stop, tokenizer=tok)
		result: dict[str, Any] = {}
		thread = threading.Thread(target=_generate_into, args=(result, model, kwargs), daemon=True)
		self._start(thread)
		# This suspended frame must not keep the weights alive: unload() frees them right after the
		# generate thread exits, possibly before the server gets around to closing this generator.
		del model, inputs, kwargs
		text = ""
		for fragment in streamer:
			if fragment:  # the streamer flushes empty strings at token boundaries it cannot decode yet
				text += fragment
				yield {"token": fragment}
		thread.join()
		if self._stop.is_set():
			raise RuntimeError("model unloaded")  # do not pass off a stopped generation as complete
		if "error" in result:
			raise RuntimeError(f"generate failed: {result['error']}")

		ids = result["ids"][0]
		completion_tokens = int(ids.shape[0]) - prompt_tokens
		if completion_tokens > 0 and int(ids[-1]) in eos_ids:
			stop_reason = "eos"
		elif params.stop and any(text.endswith(s) for s in params.stop):
			stop_reason = "stop"
		elif completion_tokens >= params.max_tokens:
			stop_reason = "length"
		else:
			stop_reason = "eos"
		del ids, result
		yield {"stop_reason": stop_reason}
		yield {"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
						 "context_length": self.context_length()}}
