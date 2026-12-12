"""Pinned GPT-OSS rendering and vLLM completion transport."""

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from .prompts import INSTRUCTIONS, LIMITS, parse_final

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
TEMPLATE_SHA256 = "949f918f62563e2d7cf4a141a2b6484c8915a6e505b37dbc7dfd41ae8ca6e71d"
TEMPLATE_DATE = "2026-12-10"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0, "repetition_penalty": 1.0}


def digest(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def settings():
    return {
        "model": MODEL,
        "revision": REVISION,
        "tokenizer_revision": REVISION,
        "chat_template_sha256": TEMPLATE_SHA256,
        "template_date": TEMPLATE_DATE,
        "reasoning_effort": "low",
        "sampling": SAMPLING,
        "max_tokens": LIMITS,
        "prompts": INSTRUCTIONS,
        "confidence_format": "strict-harmony-answer-confidence-v1",
        "grader": "triviaqa-em/hotpot-em/math-verify-0.9.0/v1",
    }


def load_tokenizer():
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    source = tokenizer.chat_template
    if not isinstance(source, str) or hashlib.sha256(source.encode()).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("checkpoint chat template digest differs from the pinned file")
    clock = 'strftime_now("%Y-%m-%d")'
    if source.count(clock) != 1:
        raise ValueError("could not pin the template date")
    tokenizer.chat_template = source.replace(clock, json.dumps(TEMPLATE_DATE))
    return tokenizer


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@cache
def _job_headers(origin):
    host = urlsplit(origin)
    match = re.fullmatch(r"([a-f0-9]{24})--([0-9]+)\.hf\.jobs", host.netloc)
    if host.scheme != "https" or not match:
        return {}
    from huggingface_hub import HfApi, get_token  # noqa: PLC0415

    api = HfApi()
    job = api.inspect_job(job_id=match[1], namespace=api.whoami()["name"])
    if origin not in (job.status.expose_urls or []) or int(match[2]) not in (job.expose or []):
        raise ValueError("expected an authenticated port on a job in the current HF account")
    return {"Authorization": "Bearer " + get_token()}


def transport(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    host = urlsplit(url)
    headers.update(_job_headers(f"{host.scheme}://{host.netloc}"))
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=180) as response:
        return json.load(response)


class Answerer:
    def __init__(self, base_url, deployment, *, local_cache_roots=None):
        self.url = base_url.rstrip("/").removesuffix("/v1")
        if deployment["image"] != IMAGE or not deployment["launch_line"]:
            raise ValueError("supply the image and actual launch_line from the provider invocation")
        server = transport(self.url + "/server_info?config_format=json")
        config = server["vllm_config"]
        model = config["model_config"]
        identity = server["vllm_env"].get("VLLM_HALO_PATCHES", "")
        model_name, tokenizer_name = model["model"], model.get("tokenizer")
        if local_cache_roots is not None and model_name != MODEL:
            canonical, mounted = local_cache_roots
            relative = Path("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
            snapshot = canonical / relative
            if (
                urlsplit(self.url).hostname != "127.0.0.1"
                or not canonical.is_absolute()
                or not mounted.is_absolute()
                or model_name != snapshot.as_posix()
                or tokenizer_name != model_name
                or model.get("tokenizer_revision") != REVISION
                or not snapshot.is_dir()
                or not snapshot.samefile(mounted / relative)
            ):
                raise ValueError("Unverified offline model or tokenizer snapshot")
            model_name = tokenizer_name = MODEL
        if (model_name, model["revision"], model.get("tokenizer_revision") or model["revision"]) != (
            MODEL,
            REVISION,
            REVISION,
        ):
            raise ValueError("endpoint checkpoint/tokenizer mismatch")
        if (
            tokenizer_name not in (None, MODEL)
            or not str(model["dtype"]).endswith("bfloat16")
            or model.get("quantization")
        ):
            raise ValueError("endpoint does not serve the pinned BF16 tokenizer/model")
        if model.get("generation_config") != "vllm":
            raise ValueError("launch vLLM with --generation-config vllm to keep the declared decoding settings")
        if (
            config["parallel_config"]["tensor_parallel_size"] != 1
            or config["parallel_config"]["pipeline_parallel_size"] != 1
        ):
            raise ValueError("expected a single-GPU frozen answerer")
        if config["kernel_config"]["moe_backend"] != "triton" or not identity.startswith("0.32.0|"):
            backend = config["kernel_config"]["moe_backend"]
            raise ValueError(
                f"expected patched Halo 1.3.1 and Triton, got identity={identity!r}, moe_backend={backend!r}"
            )
        self.provenance = {
            "image": deployment["image"],
            "launch_line": deployment["launch_line"],
            "engine_identity": identity,
            "dtype": model["dtype"],
            "parallel_layout": [1, 1],
            "generation_config": model["generation_config"],
            "model_revision": model["revision"],
            "tokenizer_revision": REVISION,
        }
        if local_cache_roots is not None:
            self.provenance.update(reported_model=model["model"], reported_tokenizer=model.get("tokenizer"))
        self.tokenizer = load_tokenizer()

    def generate(self, branch, chat, seed):
        inputs = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            reasoning_effort="low",
        )["input_ids"]
        payload = {
            "model": MODEL,
            "prompt": inputs,
            "max_tokens": LIMITS[branch],
            "seed": seed,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "stop_token_ids": [200002],
            **SAMPLING,
        }
        started = time.monotonic()
        record = {
            "seed": seed,
            "prompt_ids_sha256": digest(inputs),
            "prompt_tokens": len(inputs),
            "answer": None,
            "confidence": None,
            "correct": None,
            "generated_tokens": 0,
            "searches": 0,
            "usage_known": False,
        }
        try:
            reply = transport(self.url + "/v1/completions", payload)
            if reply["model"] != MODEL:
                raise RuntimeError("completion came from a different model; verify the endpoint before resuming")
            choice = reply["choices"][0]
            raw = choice["text"]
            if not isinstance(raw, str):
                raise ValueError("completion text is missing")
            record["raw"] = raw
            reason = choice["finish_reason"]
            record["finish_reason"] = reason
            tokens = reply["usage"]["completion_tokens"]
            if type(tokens) is not int or tokens < 0:
                raise ValueError("invalid completion token count")
            record.update(generated_tokens=tokens, usage_known=True)
            if reason == "length":
                record["status"] = "truncated"
            elif reason != "stop":
                record.update(status="error", failure=f"unexpected finish_reason {reason}")
            else:
                try:
                    answer, confidence = parse_final(raw, branch)
                    record.update(status="ok", answer=answer, confidence=confidence)
                except ValueError as exc:
                    record.update(status="parse_error", failure=str(exc))
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            record.update(status="error", failure=f"malformed completion response ({type(exc).__name__})")
        except TimeoutError:
            record.update(status="timeout", failure="completion timed out")
        except urllib.error.HTTPError as exc:
            record.update(status="error", failure=f"HTTP {exc.code}")
        except urllib.error.URLError as exc:
            record.update(
                status="timeout" if isinstance(exc.reason, TimeoutError) else "error",
                failure=type(exc.reason).__name__,
            )
        record["latency_ms"] = round(1000 * (time.monotonic() - started), 3)
        return record
