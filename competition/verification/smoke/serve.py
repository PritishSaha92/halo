"""Replay held-out decisions on a single vLLM GPU and compare their target-token probabilities with Halo."""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from competition.verification.generation.model import IMAGE, MODEL, REVISION, Answerer, load_tokenizer, transport
from competition.verification.pilot_worker import wait_for_server
from eval.policy import ACTIONS, action_scores, completion_ids

URL = "http://127.0.0.1:8000"
ARMS = ("base", "sft", "z_norm", "mean_center")
SERVING_EVIDENCE = ("deployment.json", "scores.jsonl", "parity.json")
BATCH_SHAPE_INDICES = (0, 17)


def serving_gpu():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    names = [line.strip() for line in gpu.splitlines() if line.strip()]
    if len(names) != 1:
        raise RuntimeError(f"Serving requires exactly one visible GPU, found {names}")
    return names[0]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf8") as draft:
        json.dump(value, draft, indent=2, allow_nan=False)
        draft.write("\n")
    os.replace(draft.name, path)


def verify_source(reference, adapter):
    if (reference["model"], reference["model_revision"]) != (MODEL, REVISION):
        raise ValueError("Halo reference was scored from different base weights")
    hashes = {"adapter_sha256": None, "adapter_config_sha256": None}
    if adapter:
        cfg = json.loads((adapter / "adapter_config.json").read_bytes())
        if (cfg.get("base_model_name_or_path"), cfg.get("revision"), cfg.get("r")) != (MODEL, REVISION, 32):
            raise ValueError("Adapter base, revision or rank differs from the smoke training config")
        provenance = json.loads((adapter / "training_provenance.json").read_bytes())
        if provenance.get("gpt_oss_attention_sinks") != "live":
            raise ValueError("The saved GPT-OSS smoke adapter must use live frozen attention sinks")
        hashes = {
            "adapter_sha256": file_hash(adapter / "adapter_model.safetensors"),
            "adapter_config_sha256": file_hash(adapter / "adapter_config.json"),
        }
    if any(reference.get(k) != v for k, v in hashes.items()):
        raise ValueError("Adapter files differ from the trainer's reference")
    return {"model": MODEL, "model_revision": REVISION, **hashes}


def merge_file_hashes(directory):
    weights = sorted(directory.glob("model*.safetensors"))
    if not weights or not (directory / "config.json").is_file():
        raise ValueError("Halo merge is missing its configuration or weights")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        listed = set(json.loads(index.read_bytes())["weight_map"].values())
        if listed != {p.name for p in weights}:
            raise ValueError("Merged model index and saved weights differ")
    elif len(weights) != 1 or weights[0].name != "model.safetensors":
        raise ValueError("Sharded merged model is missing its weight index")
    configs = sorted(p for p in directory.glob("*.json") if p.name != "smoke-merge.json")
    return {p.name: file_hash(p) for p in weights + configs}


def verify_merge(directory, source):
    receipt = json.loads((directory / "smoke-merge.json").read_bytes())
    if receipt.get("source") != source or receipt.get("files") != merge_file_hashes(directory):
        raise ValueError("Merged serving directory differs from the verified Halo merge")


def prepare_merge(destination, adapter, source):
    """Merge through Halo's streaming exporter on the training image and publish a receipt when complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify_merge(destination, source)
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / "model"
        cmd = [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter),
            "--base_revision",
            REVISION,
            "--output_dir",
            str(output),
            "--streaming",
        ]
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[3], check=True)
        save_json(
            output / "smoke-merge.json",
            {
                "source": source,
                "command": cmd,
                "files": merge_file_hashes(output),
            },
        )
        output.rename(destination)


def launch_command(adapter, merged, template, *, adapter_name="policy"):
    args = ["vllm", "serve", str(merged) if merged else MODEL]
    if merged:
        args.extend(["--served-model-name", "policy", "--tokenizer", MODEL])
    else:
        args.extend(["--revision", REVISION])
    args.extend(
        [
            "--tokenizer-revision",
            REVISION,
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--moe-backend",
            "triton",
            "--generation-config",
            "vllm",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
            "--chat-template",
            str(template),
            "--max-model-len",
            "8192",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )
    if adapter and not merged:
        registration = json.dumps({"name": adapter_name, "path": str(adapter), "base_model_name": MODEL})
        args.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", registration])
    return args


def _score_tokens(send, model, prefix, suffixes):
    token_logps = {}

    def capture(url, payload):
        reply = send(url, payload)
        for choice in reply["choices"]:
            action = ACTIONS[choice["index"]]
            token_logps[action] = [
                position[str(token)]["logprob"]
                for token, position in zip(suffixes[action], choice["prompt_logprobs"][len(prefix) :], strict=True)
            ]
        return reply

    return action_scores(capture, URL, model, 0, prefix, suffixes), token_logps


def probe_batch_shape(rows, model, send=transport):
    """Replay each original batched prompt alone and use the same four-action scoring and tie rule."""

    def send_singly(url, payload):
        combined = []
        for index, tokens in enumerate(payload["prompt"]):
            reply = send(url, {**payload, "prompt": [tokens]})
            if reply["model"] != model or [c["index"] for c in reply["choices"]] != [0]:
                raise ValueError("Single-prompt probe returned an unexpected model or choice index")
            combined.append({**reply["choices"][0], "index": index})
        return {"model": model, "choices": combined}

    result = []
    for index in BATCH_SHAPE_INDICES:
        row = rows[index]
        if row["index"] != index:
            raise ValueError("Batch-shape probe row order changed")
        scores, token_logps = _score_tokens(send_singly, model, row["prompt_ids"], row["completion_ids"])
        actions = {}
        for action in ACTIONS:
            batched = row["token_logprobs"][action]
            single = token_logps[action]
            gaps = [s - b for s, b in zip(single, batched, strict=True)]
            actions[action] = {
                "completion_ids": row["completion_ids"][action],
                "batched_token_logprobs": batched,
                "single_token_logprobs": single,
                "single_minus_batch_per_token": gaps,
                "mean_absolute_nats_per_token": math.fsum(map(abs, gaps)) / len(gaps),
                "max_absolute_nats_per_token": max(map(abs, gaps)),
                "batched_score": row["scores"][action],
                "single_score": scores[action],
                "single_minus_batch_score": scores[action] - row["scores"][action],
            }
        result.append(
            {
                "index": index,
                "prompt_ids": row["prompt_ids"],
                "batched_choice": row["choice"],
                "single_choice": max(ACTIONS, key=scores.__getitem__),
                "actions": actions,
            }
        )
    return {"indices": BATCH_SHAPE_INDICES, "model": model, "rows": result}


def score_rows(reference, tokenizer, model, stream, send=transport):
    rows = []
    expected = reference["rows"]
    if [row["index"] for row in expected] != list(range(40)):
        raise ValueError("Expected 40 unique, ordered held-out reference rows")
    for row in expected:
        prefix, suffixes = completion_ids(tokenizer, row["messages"])
        scores, token_logps = _score_tokens(send, model, prefix, suffixes)
        record = {
            "index": row["index"],
            "label": row["label"],
            "prompt_ids": prefix,
            "completion_ids": suffixes,
            "token_logprobs": token_logps,
            "scores": scores,
            "choice": max(ACTIONS, key=scores.__getitem__),
        }
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        rows.append(record)
    return rows


def compare(reference, rows):
    """Compare the independent render and per-token probabilities in fixed holdout order."""
    checked = []
    differences = []
    for trainer, server in zip(reference["rows"][:20], rows[:20], strict=True):
        if (server["index"], server["label"]) != (trainer["index"], trainer["label"]):
            raise ValueError("Reference and serving rows differ in ID or label")
        for scored in (trainer, server):
            if scored["choice"] != max(ACTIONS, key=scored["scores"].__getitem__):
                raise ValueError("Saved decision differs from its highest-scoring action")
        equal = trainer["prompt_ids"] == server["prompt_ids"] and trainer["completion_ids"] == server["completion_ids"]
        action_gaps = {}
        if equal:
            for action in ACTIONS:
                ref = trainer["token_logprobs"][action]
                served = server["token_logprobs"][action]
                for values, scored in ((ref, trainer), (served, server)):
                    if (
                        not values
                        or len(values) != len(server["completion_ids"][action])
                        or not all(math.isfinite(v) and v <= 1e-5 for v in values)
                        or not math.isclose(math.fsum(values), scored["scores"][action], rel_tol=1e-12, abs_tol=1e-12)
                    ):
                        raise ValueError(f"Malformed completion log probabilities or sum for {action}")
                gaps = [abs(x - y) for x, y in zip(ref, served, strict=True)]
                differences.extend(gaps)
                action_gaps[action] = {
                    "halo_token_logprobs": ref,
                    "vllm_token_logprobs": served,
                    "vllm_minus_halo_per_token": [s - r for r, s in zip(ref, served, strict=True)],
                    "token_mean_absolute": math.fsum(gaps) / len(gaps),
                    "token_max_absolute": max(gaps),
                    "halo_sum": trainer["scores"][action],
                    "vllm_sum": server["scores"][action],
                }
        checked.append(
            {
                "index": server["index"],
                "exact_ids": equal,
                "halo_choice": trainer["choice"],
                "vllm_choice": server["choice"],
                "actions": action_gaps,
            }
        )
    means = [a["token_mean_absolute"] for r in checked for a in r["actions"].values()]
    return {
        "exact_ids_first_10": sum(r["exact_ids"] for r in checked[:10]),
        "exact_ids_first_20": sum(r["exact_ids"] for r in checked),
        "agreements_first_20": sum(r["vllm_choice"] == r["halo_choice"] for r in checked),
        "token_count": len(differences),
        "mean_absolute_nats_per_token": math.fsum(differences) / len(differences) if differences else None,
        "max_absolute_nats_per_token": max(differences, default=None),
        "largest_action_mean_absolute_nats_per_token": max(means, default=None),
        "compared_action_means": len(means),
        "action_means_at_or_above_0_1": sum(m >= 0.1 for m in means),
        "all_80_action_means_below_0_1": len(means) == 80 and max(means) < 0.1,
        "rows": checked,
    }


def verify_baseline(reference, baseline):
    fields = ("index", "messages", "label")
    if (
        any(
            any(row[key] != base[key] for key in fields)
            for row, base in zip(reference["rows"], baseline["rows"], strict=True)
        )
        or reference["train_label_counts"] != baseline["train_label_counts"]
    ):
        raise ValueError("Before/after accuracy would compare different smoke datasets")
    train_counts = reference["train_label_counts"]
    holdout_counts = Counter(r["label"] for r in reference["rows"])
    if train_counts != dict.fromkeys(ACTIONS, 50) or holdout_counts != dict.fromkeys(ACTIONS, 10):
        raise ValueError("Expected a balanced 200-row training split and separate 40-row holdout")
    most_frequent = max(ACTIONS, key=train_counts.__getitem__)
    return {
        "train_label_counts": train_counts,
        "heldout_label_counts": holdout_counts,
        "most_frequent_training_action": most_frequent,
        "most_frequent_accuracy": holdout_counts[most_frequent] / 40,
        "uniform_random_expected_accuracy": 0.25,
        "before_training_halo_base_accuracy": baseline["accuracy"],
    }


def evidence_names(probe_batch_shape):
    return (*SERVING_EVIDENCE, "batch_shape.json") if probe_batch_shape else SERVING_EVIDENCE


def completed_report(output, expected, *, record_comparison=False):
    try:
        report = json.loads((output / "report.json").read_bytes())
        if any(report.get(k) != v for k, v in expected.items()):
            return None
        numerical_pass = report["parity"]["all_80_action_means_below_0_1"]
        if numerical_pass is True:
            if report["status"] != "completed" or report.get("tolerance_status", "passed") != "passed":
                return None
        elif not (
            record_comparison
            and numerical_pass is False
            and report["status"] == "comparison_recorded_parity_failed"
            and report["tolerance_status"] == "failed"
        ):
            return None
        if report["parity"]["exact_ids_first_20"] != 20 or report["parity"]["exact_ids_first_10"] != 10:
            return None
        attempt = (output / report["attempt"]).resolve()
        if attempt.parent != output.resolve() or not attempt.name.startswith("attempt-"):
            return None
        if json.loads((attempt / "report.json").read_bytes()) != report:
            return None
        names = evidence_names(report.get("probe_batch_shape", False))
        if report["evidence_sha256"] != {name: file_hash(attempt / name) for name in names}:
            return None
        parity = json.loads((attempt / "parity.json").read_bytes())
        if report["parity"] != {k: v for k, v in parity.items() if k != "rows"}:
            return None
        return report
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


def run(args):
    root, arm = args.run_dir.resolve(), args.arm
    adapter = None if arm == "base" else (args.adapter or root / arm / "adapter").resolve()
    if arm == "base" and (args.adapter or args.merged or args.prepare_merge):
        raise ValueError("A base-model run cannot load or merge an adapter")
    if args.probe_batch_shape and arm != "base":
        raise ValueError("The batch-shape probe requires the frozen base")
    reference_path = root / "reference" / f"{arm}.json"
    reference = json.loads(reference_path.read_bytes())
    source = verify_source(reference, adapter)
    merged_dir = root / "merged" / arm
    if args.prepare_merge:
        prepare_merge(merged_dir, adapter, source)
        return
    base_reference_path = root / "reference/base.json"
    baseline = json.loads(base_reference_path.read_bytes())
    verify_source(baseline, None)
    baselines = verify_baseline(reference, baseline)
    base_reference_hash = file_hash(base_reference_path)
    base_report_hash = None
    gpu = serving_gpu()
    if adapter:
        base_output = root / "serving/base"
        base_report = completed_report(
            base_output,
            {"arm": "base", "merged": False, "reference_sha256": base_reference_hash},
            record_comparison=args.record_comparison,
        )
        if not base_report or not base_report.get("ordinary_base_response", {}).get("passed"):
            raise ValueError("First score the same inputs and verify ordinary answering on the frozen base server")
        base_report_hash = file_hash(base_output / "report.json")
        baselines["vllm_base_accuracy"] = base_report["accuracy"]
        baselines["vllm_base_tolerance_status"] = base_report.get("tolerance_status", "passed")
        baselines["vllm_base_gpu"] = base_report["deployment"].get("gpu")
    output = root / "serving" / arm
    output.mkdir(parents=True, exist_ok=True)
    merged = merged_dir if args.merged else None
    template = args.data / "policy.jinja"
    template_hash = file_hash(template)
    if reference["template_sha256"] != template_hash or baseline["template_sha256"] != template_hash:
        raise ValueError("Reference and serving templates differ")
    if merged:
        verify_merge(merged, source)
    cmd = launch_command(adapter, merged, template)
    deployment = {"image": IMAGE, "launch_line": shlex.join(cmd), "source": source, "gpu": gpu}
    if adapter and not merged:
        deployment["adapters"] = {"policy": {"path": str(adapter), "revision": source["adapter_sha256"]}}
    identity = {
        "arm": arm,
        "merged": bool(merged),
        "merge_receipt_sha256": file_hash(merged / "smoke-merge.json") if merged else None,
        "reference_sha256": file_hash(reference_path),
        "base_reference_sha256": base_reference_hash,
        "base_serving_report_sha256": base_report_hash,
        "template_sha256": template_hash,
        "worker_sha256": file_hash(Path(__file__)),
        "probe_batch_shape": args.probe_batch_shape,
        "deployment": deployment,
    }
    if args.reuse_completed:
        saved = completed_report(output, identity, record_comparison=args.record_comparison)
        if saved:
            sys.stdout.write(f"Verified saved {arm} serving comparison: {saved['status']}. Skipping replay.\n")
            return
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=output))
    save_json(attempt / "deployment.json", deployment)
    report = {**identity, "status": "starting", "attempt": attempt.name, "record_comparison": args.record_comparison}
    save_json(output / "report.json", report)
    with (
        (attempt / "server.log").open("wb") as log,
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as server,
    ):
        try:
            wait_for_server(server)
            cards = transport(URL + "/v1/models")["data"]
            model = "policy" if adapter else MODEL
            card = next(c for c in cards if c["id"] == model)
            if merged:
                if card["root"] != str(merged):
                    raise ValueError("Merged server card points to different weights")
                info = transport(URL + "/server_info?config_format=json")
                config = info["vllm_config"]
                ident = info["vllm_env"].get("VLLM_HALO_PATCHES", "")
                if (
                    config["model_config"]["model"] != str(merged)
                    or config["kernel_config"]["moe_backend"] != "triton"
                    or not ident.startswith("0.32.0|")
                ):
                    raise ValueError("Merged server identity differs from the requested deployment")
                report["merged_engine_identity"] = ident
                tokenizer = load_tokenizer()
            else:
                endpoint = Answerer(URL, deployment)
                tokenizer = endpoint.tokenizer
                report["endpoint"] = endpoint.provenance
                if adapter and (card["root"] != str(adapter) or card.get("parent") != MODEL):
                    raise ValueError("Served policy card differs from the expected adapter and base")
                question = "What is two plus two? Reply with the single numeral."
                reply = transport(
                    URL + "/v1/chat/completions",
                    {
                        "model": MODEL,
                        "messages": [{"role": "user", "content": question}],
                        "reasoning_effort": "low",
                        "temperature": 0,
                        "max_tokens": 256,
                        "seed": 0,
                    },
                )
                choice = reply["choices"][0]
                answer = choice["message"].get("content") or ""
                passed = reply["model"] == MODEL and choice["finish_reason"] == "stop" and answer.strip() == "4"
                report["ordinary_base_response"] = {"question": question, "answer": answer, "passed": passed}
            if template.read_bytes() != tokenizer.chat_template.encode("utf8"):
                raise ValueError("Mounted training chat template differs from the pinned scorer template")
            with (attempt / "scores.jsonl").open("x", encoding="utf8") as stream:
                rows = score_rows(reference, tokenizer, model, stream)
            parity = compare(reference, rows)
            save_json(attempt / "parity.json", parity)
            accuracy = sum(r["choice"] == r["label"] for r in rows) / len(rows)
            report.update(
                **baselines,
                accuracy=accuracy,
                action_counts=Counter(r["choice"] for r in rows),
                delta_from_before_training_halo_base=accuracy - baseline["accuracy"],
                parity={k: v for k, v in parity.items() if k != "rows"},
            )
            if adapter:
                report["delta_from_vllm_base"] = accuracy - baselines["vllm_base_accuracy"]
            if not merged and not report["ordinary_base_response"]["passed"]:
                raise RuntimeError("Frozen-base chat response failed the ordinary answer check")
            if parity["exact_ids_first_20"] != 20:
                raise RuntimeError("Trainer and serving IDs differ; see parity.json")
            if args.probe_batch_shape:
                save_json(attempt / "batch_shape.json", probe_batch_shape(rows, model))
            report["evidence_sha256"] = {
                name: file_hash(attempt / name) for name in evidence_names(args.probe_batch_shape)
            }
            numerical_pass = parity["all_80_action_means_below_0_1"]
            report["tolerance_status"] = "passed" if numerical_pass else "failed"
            if not numerical_pass and not args.record_comparison:
                raise RuntimeError("Trainer and serving completion log probabilities differ; see parity.json")
            report["status"] = "completed" if numerical_pass else "comparison_recorded_parity_failed"
            sys.stdout.write(
                f"{arm}: {report['status']}; largest per-action mean absolute gap "
                f"{parity['largest_action_mean_absolute_nats_per_token']:.6g} nats/token\n"
            )
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            save_json(attempt / "report.json", report)
            save_json(output / "report.json", report)
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--data", type=Path, default=Path("/mnt/halo/smoke/data"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--reuse-completed", action="store_true", help="Reuse matching, verified serving results")
    parser.add_argument(
        "--record-comparison",
        action="store_true",
        help="Record a fully measured numerical tolerance miss and continue",
    )
    parser.add_argument(
        "--probe-batch-shape", action="store_true", help="Replay base rows 0 and 17 using one HTTP request per action"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-merge", action="store_true", help="Run Halo's fallback merge in the training image")
    modes.add_argument("--merged", action="store_true", help="Serve the verified fallback merge on its own")
    run(parser.parse_args())
