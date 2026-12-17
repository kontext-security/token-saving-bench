#!/usr/bin/env python3
"""Pinned Headroom, Parsec and Caveman with local scoring against an offline Codex provider.

An explicit integration diagnostic, never a unit test or benchmark score. All
model traffic terminates at the loopback fixture. Mock native usage is retained
for protocol checks but MUST NOT enter a campaign ledger. Preparation downloads
public, immutable source/model artifacts only; execution sets HF offline and
uses fresh private homes. Nothing marks a campaign arm ready.

Example (dependency environments are prepared separately):
  python3 scripts/check-proxy-compression.py prepare --assets /tmp/proxy-assets \
    --sources /tmp/proxy-sources
  python3 scripts/check-proxy-compression.py run --method headroom \
    --assets /tmp/proxy-assets --output /tmp/headroom-native-proof \
    --codex /path/to/codex --headroom-python /path/to/venv/bin/python
  python3 scripts/check-proxy-compression.py run --method parsec \
    --assets /tmp/proxy-assets --output /tmp/parsec-native-proof \
    --codex /path/to/codex --brain-python /path/to/venv/bin/python
  python3 scripts/check-proxy-compression.py run --method caveman-proxy-mcp \
    --output /tmp/caveman-native-proof --codex /path/to/codex \
    --caveman-binary /path/to/caveman-proxy_linux_amd64 \
    --caveman-mcp-binary /path/to/caveman-mcp_linux_amd64

Source install: headroom[proxy] from the pinned tree (Python >=3.10, maturin /
Rust1.95); parsec/packages/brain[embed] (Python >=3.11, torch2.2). Exact resolved
dependency freezes, source bytes, binary hashes and model checksums are saved.
Headroom uses mode=cache, semantic response cache OFF, official CCR defaults.
Parsec uses its real self-host v2 brain, BGE CPU, calibrated coverage0.70,
protect-current ON and the default50k cache guard; no hash/mock scorer or tau
override. Caveman (Go binaries from the pinned 3.2.0 tree) runs its api-key
Codex route in compress mode with TOON best-of, launched by the same
efficiency_bench.proxy_arm code as the arm; off is record mode. caveman-proxy
claims no recovery. caveman-proxy-mcp adds caveman-mcp behind the arm's relay to
Codex's config, and its on case must cut the large tool output behind a ccr
handle and return the exact original to Codex through a code-mode retrieve
call. Linux native/container compatibility requires a separate check.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse
import urllib.request


CODEX_VERSION = "codex-cli 0.162.0"
SOURCES = {
    "headroom": ("headroomlabs-ai/headroom", "855390d6110e0bbb199d9b97025baac16c2f5cf3"),
    "parsec": ("daseinlabs/parsec", "57d14b82aa85dc7988f912bb74064e6d1614dd45"),
}
SOURCE_ARCHIVE_SHA256 = {
    "headroom": "c3a56afe69bedfb3903e10c0a3994769e113024d4a65dd6b47b185c2ab58dcdb",
    "parsec": "2e220deb9a5dcd53a344d73979123fe1ffd0c5853fb99963bf519fffdaf6e3d4",
}
MODELS = {
    "kompress": ("chopratejas/kompress-v2-base", "b1563631b35bfdcee37587ad530147497d820d4c",
                 ("onnx/kompress-int8-wo.onnx",)),
    "modernbert": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8",
                   ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")),
    "curator": ("parsecai/curator", "b48c223777f3178910582d2d7dd5cb16d46cef82",
                ("curator_v7-9_10nn_prod.pt",)),
    "bge": ("BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
            ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.txt")),
}
WEIGHT_SHA256 = {
    "kompress": "c47ddd764dec5cf91fd1f10cf69e5538dd2a49d913828da7f6a993931cc7904f",
    "curator": "54c8d0c73bf9b89a82587fccafcccb84c832de0f37353da48af245f919096ae5",
    "bge": "45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7",
}
PARSEC_BINARIES = {
    ("Darwin", "arm64"): ("parsec-darwin-arm64", "dab298c20ca1775487b2424937bebd9b14abc9199a7a9772e1b0bb5d0e3f51ce"),
    ("Linux", "x86_64"): ("parsec-linux-x64", "83cb9bc58ed25c3813d92b67fe2c2bfc1524c42d09588a8b2002f703bdfd3072"),
}
CAVEMAN = ("JuliusBrussee/caveman", "e20f07e8152a0c0360f58c09e79d30ac94329991", "3.2.0")
CAVEMAN_METHODS = ("caveman-proxy", "caveman-proxy-mcp")
METHODS = tuple(SOURCES) + CAVEMAN_METHODS
CCR_MARKER = re.compile(r"<<ccr:(ccr_[0-9a-f]{32})>>")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else (json.dumps(data, indent=2) + "\n").encode())
    path.chmod(0o600)


def loopback(url):
    """No arbitrary provider host, redirect or inherited credential is admitted."""
    p = urllib.parse.urlparse(url)
    if (p.scheme != "http" or p.hostname != "127.0.0.1" or p.port is None
            or p.username or p.password or p.query or p.fragment):
        raise ValueError("Diagnostic endpoints must be plain HTTP127.0.0.1 with explicit port")
    return url


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise ValueError("Offline loopback fixture refuses HTTP redirects")


def loopback_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def decode_request(raw, encoding=""):
    if encoding.lower() == "gzip":
        raw = gzip.decompress(raw)
    elif encoding:
        raise ValueError("Unsupported diagnostic content encoding: " + encoding)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Responses body is not an object")
    return parsed


def parse_sse(data):
    """Strictly retain semantic events, including split-safe complete usage."""
    text = data.decode("utf-8").replace("\r\n", "\n")
    rows = []
    for block in text.split("\n\n"):
        lines = block.splitlines()
        fields = [x[5:].lstrip() for x in lines if x.startswith("data:")]
        if not fields:
            continue  # Heartbeats/comments are allowed, never counted as output.
        payload = "\n".join(fields)
        if payload == "[DONE]":
            continue
        row = json.loads(payload)
        if not isinstance(row, dict) or not isinstance(row.get("type"), str):
            raise ValueError("Invalid Responses semantic event")
        names = [x[6:].strip() for x in lines if x.startswith("event:")]
        if names and names != [row["type"]]:
            raise ValueError("SSE event name differs from its JSON type")
        rows.append(row)
    complete = [r for r in rows if r["type"] == "response.completed"]
    if len(complete) != 1 or any(r["type"] in ("response.failed", "error") for r in rows):
        raise ValueError("Missing/duplicate successful response.completed")
    response = complete[0].get("response", {})
    if response.get("status") != "completed" or not isinstance(response.get("output"), list):
        raise ValueError("Incomplete native Responses output")
    usage = response.get("usage")
    if not isinstance(usage, dict) or any(not isinstance(usage.get(k), int)
            for k in ("input_tokens", "output_tokens", "total_tokens")):
        raise ValueError("Native completed usage is unavailable")
    for item in response["output"]:
        done = [r.get("item") for r in rows if r["type"] == "response.output_item.done"
                and r.get("item", {}).get("id") == item.get("id")]
        if len(done) != 1 or done[0] != item:
            raise ValueError("Completed output item was lost from client SSE")
        if item.get("type") == "function_call":
            arguments = [r.get("arguments") for r in rows
                         if r["type"] == "response.function_call_arguments.done"
                         and r.get("item_id") == item.get("id")]
            delta = "".join(r.get("delta", "") for r in rows
                            if r["type"] == "response.function_call_arguments.delta"
                            and r.get("item_id") == item.get("id"))
            if arguments != [item["arguments"]] or delta != item["arguments"]:
                raise ValueError("Native function arguments were lost from client SSE")
    return rows, response


def completion_equivalent(upstream_response, client_sse):
    rows, response = parse_sse(client_sse)
    for key in ("id", "status", "model", "output", "usage"):
        if response.get(key) != upstream_response.get(key):
            raise ValueError("Proxy changed completed provider " + key)
    return dict(client_events=len(rows), completed_output_and_native_usage_preserved=True)


def compare_requests(original, rewritten, method, off=False):
    """Verify model identity/opaque history; report intended context rewrites."""
    if off:
        if original != rewritten:
            raise ValueError("Compression-off changed the native request")
        return dict(compression_off_passthrough=True, changed_tool_outputs=0)
    allowed = {"input"} if method in CAVEMAN_METHODS else {"input", "instructions", "tools"}
    if method == "headroom":
        allowed.add("stream")  # Official CCR buffers JSON and reconstructs SSE.
    changes = sorted(k for k in set(original) | set(rewritten) if original.get(k) != rewritten.get(k))
    if any(k not in allowed for k in changes):
        raise ValueError("Proxy changed a model/limit/cache/effort field: " + repr(changes))
    originals = original.get("input", [])
    rewritten_items = rewritten.get("input", [])
    if not isinstance(originals, list) or not isinstance(rewritten_items, list):
        raise ValueError("Native stateless item history was not retained")
    original_ids = [(r.get("type"), r.get("call_id"), r.get("id"), r.get("role")) for r in originals]
    new_ids = [(r.get("type"), r.get("call_id"), r.get("id"), r.get("role")) for r in rewritten_items]
    if original_ids != new_ids:
        raise ValueError("Proxy removed/reordered native Responses history items")
    changed, tool_description_changes = [], 0
    for a, b in zip(originals, rewritten_items):
        if a == b:
            continue
        if a.get("type") in ("function_call_output", "custom_tool_call_output"):
            aa, bb = dict(a), dict(b)
            aa.pop("output", None); bb.pop("output", None)
            if aa != bb or type(a.get("output")) is not type(b.get("output")):
                raise ValueError("Proxy changed function-call identity")
            before, after = (json.dumps(x["output"]) if not isinstance(x["output"], str) else x["output"]
                             for x in (a, b))
            changed.append(dict(call_id=a["call_id"], type=a["type"], original_bytes=len(before.encode()),
                                rewritten_bytes=len(after.encode()), original_sha256=digest(before.encode()),
                                rewritten_sha256=digest(after.encode()),
                                ccr_handles=CCR_MARKER.findall(output_text(b["output"]))))
        elif a.get("type") == "additional_tools" and method == "headroom":
            # Headroom compresses native descriptions too. Preserve identities,
            # schemas, grammar and nesting; record this part of the treatment.
            if strip_tool_descriptions(a) != strip_tool_descriptions(b):
                raise ValueError("Headroom changed tool routing/schema/grammar")
            tool_description_changes += 1
        elif a.get("type") in ("reasoning", "function_call", "custom_tool_call") or a.get("role") == "assistant":
            raise ValueError("Proxy changed assistant, opaque reasoning or tool-call content")
        elif method == "parsec":
            raise ValueError("Parsec changed a protected user/system item")
    return dict(changed_top_level_fields=changes, changed_tool_outputs=len(changed),
                native_tool_description_items_changed=tool_description_changes,
                tool_changes=changed, upstream_stream=rewritten.get("stream"),
                model_and_generation_settings_preserved=True,
                opaque_reasoning_and_call_history_preserved=True)


def strip_tool_descriptions(value):
    if isinstance(value, dict):
        return {k: strip_tool_descriptions(v) for k, v in value.items()
                if not (k == "description" and isinstance(v, str))}
    if isinstance(value, list):
        return [strip_tool_descriptions(v) for v in value]
    return value


def verify_frozen_tool_history(requests):
    """Report prefix stability AFTER the first admitted compression decision.

    Current-turn protection can deliberately defer the first cut. Once a cut
    has occurred, rewriting that already-served historical output later would
    undo the advertised cache contract. Unchanged prefixes are reported too.
    """
    seen, changed, comparisons = {}, set(), 0
    for request in requests:
        for item in request.get("input", []):
            if item.get("type") != "function_call_output":
                continue
            key, content = item["call_id"], item["output"]
            if key in seen:
                comparisons += 1
                if content != seen[key]:
                    if key in changed:
                        raise ValueError("Historical tool bytes changed again after first curation")
                    changed.add(key)
            seen[key] = content
    return dict(repeated_tool_history_comparisons=comparisons,
                first_curation_transitions=len(changed),
                post_first_curation_tool_bytes_stable=True,
                provider_cache_hit_claim=False)


def fetch(url, destination):
    """Atomic public artifact fetch. Never used for a model generation request."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    with urllib.request.urlopen(url, timeout=180) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    temporary.replace(destination)
    return destination


def verify_hf_file(path, metadata):
    if Path(path).stat().st_size != metadata["size"]:
        raise ValueError("HF artifact size mismatch")
    sha = file_digest(path)
    if metadata.get("lfs"):
        if sha != metadata["lfs"]["sha256"]:
            raise ValueError("HF LFS content SHA256 mismatch")
    else:
        h = hashlib.sha1(("blob %d\0" % metadata["size"]).encode())
        h.update(Path(path).read_bytes())
        if h.hexdigest() != metadata["blobId"]:
            raise ValueError("HF Git blob identity mismatch")
    return sha


def source_proof(name, root, archive):
    """Compare every tracked archive file with the extracted source, no Git needed."""
    rows = []
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            relative = Path(*Path(member.name).parts[1:])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unexpected source archive path")
            data = tar.extractfile(member).read()
            target = Path(root) / relative
            if not target.is_file() or target.read_bytes() != data:
                raise ValueError("Pinned source differs: " + str(relative))
            rows.append(dict(path=relative.as_posix(), bytes=len(data), sha256=digest(data)))
    if not rows:
        raise ValueError("Empty source archive")
    return dict(project=name, repository=SOURCES[name][0], commit=SOURCES[name][1],
                root=str(Path(root).resolve()), archive_sha256=file_digest(archive), files=rows,
                canonical_inventory_sha256=digest(json.dumps(rows, sort_keys=True).encode()))


def prepare(args):
    assets = args.assets.resolve()
    assets.mkdir(parents=True, exist_ok=True, mode=0o700)
    proofs = []
    for name, (repo, revision) in SOURCES.items():
        tag = "v0.40.0" if name == "headroom" else "v0.2.20"
        ref_path = assets / (name + "-tag-metadata.json")
        fetch("https://api.github.com/repos/" + repo + "/git/ref/tags/" + tag, ref_path)
        ref = json.loads(ref_path.read_bytes())["object"]
        if ref["type"] == "tag":
            tag_path = assets / (name + "-annotated-tag.json")
            fetch(ref["url"], tag_path)
            ref = json.loads(tag_path.read_bytes())["object"]
        if ref["type"] != "commit" or ref["sha"] != revision:
            raise ValueError("Release tag does not resolve to pinned source")
        archive = assets / (name + "-" + revision + ".tar.gz")
        if not archive.exists():
            fetch("https://codeload.github.com/" + repo + "/tar.gz/" + revision, archive)
        if file_digest(archive) != SOURCE_ARCHIVE_SHA256[name]:
            raise ValueError("Pinned source archive SHA256 mismatch")
        proofs.append(source_proof(name, args.sources / name, archive))
    save(assets / "source-proof.json", proofs)
    jobs = []
    for name, (repo, revision, files) in MODELS.items():
        url = "https://huggingface.co/api/models/" + repo + "/revision/" + revision + "?blobs=true"
        meta_path = assets / (name + "-hf-metadata.json")
        fetch(url, meta_path)
        data = json.loads(meta_path.read_bytes())
        if data.get("sha") != revision:
            raise ValueError("HF metadata is not the requested immutable revision")
        metadata = {r["rfilename"]: r for r in data["siblings"]}
        for filename in files:
            jobs.append((name, repo, revision, filename, metadata[filename]))

    def download(job):
        name, repo, revision, filename, metadata = job
        path = assets / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / filename
        if not path.exists():
            fetch("https://huggingface.co/" + repo + "/resolve/" + revision + "/" + filename, path)
        return dict(name=name, repo=repo, revision=revision, filename=filename,
                    path=str(path), bytes=path.stat().st_size,
                    sha256=verify_hf_file(path, metadata), hf_blob=metadata)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(download, jobs))
    save(assets / "model-manifest.json", models)
    asset, sha = PARSEC_BINARIES[(platform.system(), platform.machine())]
    binary = assets / "parsec"
    if not binary.exists():
        fetch("https://github.com/daseinlabs/parsec/releases/download/v0.2.20/" + asset, binary)
    if file_digest(binary) != sha:
        raise ValueError("Pinned Parsec release checksum mismatch")
    binary.chmod(0o700)
    save(assets / "binary-proof.json", dict(asset=asset, version="0.2.20", sha256=sha,
         source_commit=SOURCES["parsec"][1], platform=platform.platform()))
    print(json.dumps(dict(prepared=True, assets=str(assets), public_artifact_fetches_only=True)))


def arm_module():
    """Caveman cases launch through the arm's own code (run from the repository checkout)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from efficiency_bench import proxy_arm
    return proxy_arm


def caveman_launch(home, port, upstream, method, off):
    """The arm's private CAVEMAN_HOME and env; the only provider upstream is the loopback mock."""
    return arm_module().caveman_config(Path(home) / ".caveman", port, loopback(upstream), method, off)


def output_text(output):
    """A tool output as text: Codex sends a string or a list of input_text parts."""
    if isinstance(output, str):
        return output
    return "".join(p.get("text", "") for p in output if isinstance(p, dict)) if isinstance(output, list) else ""


def tool_output(request, call_id):
    found = [output_text(r.get("output")) for r in request.get("input", [])
             if r.get("type") in ("function_call_output", "custom_tool_call_output") and r.get("call_id") == call_id]
    return found[-1] if found else None


def retrieve_script(handle):
    """A code-mode exec turn that calls Caveman's MCP tool as Codex exposes it."""
    return ('const r = await tools.mcp__caveman__caveman_retrieve({recovery_handle: %s});\n'
            'text(typeof r === "string" ? r : r.content.map((c) => c.text).join(""));\n' % json.dumps(handle))


def validate_assets(assets, method):
    proofs = json.loads((assets / "source-proof.json").read_bytes())
    sources = {r["project"]: r for r in proofs}
    proof = sources[method]
    if (proof["repository"], proof["commit"]) != SOURCES[method]:
        raise ValueError("Source proof does not match pinned method")
    archive = assets / (method + "-" + SOURCES[method][1] + ".tar.gz")
    if file_digest(archive) != SOURCE_ARCHIVE_SHA256[method]:
        raise ValueError("Source archive changed after preparation")
    actual_proof = source_proof(method, proof["root"], archive)
    if actual_proof["files"] != proof["files"]:
        raise ValueError("Source manifest does not describe the immutable archive")
    for row in proof["files"]:
        path = Path(proof["root"]) / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"] or file_digest(path) != row["sha256"]:
            raise ValueError("Source modified since preparation: " + row["path"])
    models = json.loads((assets / "model-manifest.json").read_bytes())
    expected_names = {"kompress", "modernbert"} if method == "headroom" else {"curator", "bge"}
    wanted = {(n, f) for n in expected_names for f in MODELS[n][2]}
    found = set()
    for row in models:
        if row["name"] not in expected_names:
            continue
        name = row["name"]
        if (row["repo"], row["revision"]) != MODELS[name][:2]:
            raise ValueError("Wrong model revision")
        if name in WEIGHT_SHA256 and (row["filename"].endswith((".onnx", ".pt", ".safetensors"))
                and row["sha256"] != WEIGHT_SHA256[name]):
            raise ValueError("Scorer weight SHA256 is not the pinned actual artifact")
        path = Path(row["path"])
        if not path.is_file() or path.stat().st_size != row["bytes"] or file_digest(path) != row["sha256"]:
            raise ValueError("Model artifact was modified")
        found.add((name, row["filename"]))
    if found != wanted:
        raise ValueError("Incomplete pinned model inventory")
    if method == "parsec":
        expected = PARSEC_BINARIES[(platform.system(), platform.machine())][1]
        if file_digest(assets / "parsec") != expected:
            raise ValueError("Wrong Parsec binary")
    return proof, [r for r in models if r["name"] in expected_names]


def response(items, index):
    return dict(id="resp_proxy_offline_%d" % index, object="response", created_at=0,
                status="completed", model="gpt-6.1-sol", output=items,
                usage=dict(input_tokens=10, input_tokens_details=dict(cached_tokens=2),
                           output_tokens=2, output_tokens_details=dict(reasoning_tokens=1), total_tokens=12))


def sse(response):
    rows = [dict(type="response.created", response=dict(response, status="in_progress", output=[]))]
    for index, item in enumerate(response["output"]):
        rows.append(dict(type="response.output_item.added", output_index=index,
                         item=dict(item, status="in_progress")))
        if item["type"] == "function_call":
            rows.append(dict(type="response.function_call_arguments.delta", item_id=item["id"],
                             output_index=index, delta=item["arguments"]))
            rows.append(dict(type="response.function_call_arguments.done", item_id=item["id"],
                             output_index=index, arguments=item["arguments"]))
        elif item["type"] == "custom_tool_call":  # Code mode's freeform `exec`.
            rows.append(dict(type="response.custom_tool_call_input.delta", item_id=item["id"],
                             output_index=index, delta=item["input"]))
            rows.append(dict(type="response.custom_tool_call_input.done", item_id=item["id"],
                             output_index=index, input=item["input"]))
        elif item["type"] == "message":
            rows.append(dict(type="response.output_text.delta", item_id=item["id"], output_index=index,
                             content_index=0, delta=item["content"][0]["text"]))
        rows.append(dict(type="response.output_item.done", output_index=index, item=item))
    rows.append(dict(type="response.completed", response=response))
    return b"".join(b"event: " + r["type"].encode() + b"\ndata: " + json.dumps(r).encode() + b"\n\n" for r in rows)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_json(url, headers=None):
    loopback(url)
    opener = loopback_opener()
    with opener.open(urllib.request.Request(url, headers=headers or {}), timeout=5) as r:
        return json.load(r)


def wait_ready(url, process, timeout=150):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if process.poll() is not None:
            raise ValueError("Local proxy/brain exited before ready")
        try:
            return get_json(url)
        except Exception:
            time.sleep(0.2)
    raise ValueError("Local proxy/brain did not become ready before deadline")


def headroom_worker(args):
    # Imports are deliberately lazy: pure CI tests do not need any proxy/model.
    import headroom
    import headroom._core
    provenance = json.loads((args.case / "provenance.json").read_bytes())
    package_root = Path(headroom.__file__).parent
    installed_rows = []
    for row in provenance["source"]["files"]:
        path = Path(row["path"])
        if path.parts[0] == "headroom" and path.suffix == ".py":
            installed = package_root / Path(*path.parts[1:])
            if not installed.is_file() or file_digest(installed) != row["sha256"]:
                raise ValueError("Installed Headroom differs from pinned Python source: " + str(path))
            installed_rows.append(row)
    save(args.case / "installed-source-proof.json", dict(files=installed_rows,
         native_core_sha256=file_digest(headroom._core.__file__), native_core_path=headroom._core.__file__))
    from headroom.transforms import kompress_compressor as k
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app
    import uvicorn
    if not k.warm_kompress_model(device="cpu", allow_download=False):
        raise ValueError("Real pinned Kompress failed to warm; fail-open is not success")
    model, tokenizer, backend = k._kompress_cache[k.HF_MODEL_ID]
    if backend != "onnx" or model._session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Wrong Kompress inference backend")
    state = dict(loaded=True, backend=backend, providers=model._session.get_providers(),
                 real_model_inference_calls=0, mock_scorer=False)
    original = model.get_scores

    def observe(*positional, **keywords):
        result = original(*positional, **keywords)
        state["real_model_inference_calls"] += 1
        save(args.case / "real-scorer.json", state)
        return result

    model.get_scores = observe
    save(args.case / "real-scorer.json", state)
    config = ProxyConfig(host="127.0.0.1", port=args.port, mode="cache",
             openai_api_url=loopback(args.upstream), optimize=not args.off,
             cache_enabled=False, rate_limit_enabled=False, offline=True,
             model_router=None, periodic_toin_stats_enabled=False)
    # The method's official defaults remain in force, including CCR retrieval.
    app = create_app(config)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


def brain_worker(args):
    from parsec_brain.vendored.symbol_graph import python_parser_backend
    from parsec_brain.vendored.local_embed import LocalEmbedClient
    from parsec_brain.bundle import load_bundle
    import torch
    torch.set_num_threads(4)
    if python_parser_backend() == "none":
        raise ValueError("Real Python grammar unavailable; zero centrality is not valid scoring")
    # Startup's own warmup fails open; independently require the exact encoder
    # to produce a finite1024-d vector before allowing the proxy to run.
    encoder = LocalEmbedClient()
    vector = encoder.embed(["Offline native Responses fixture"])[0]
    import math
    if len(vector) != 1024 or not all(math.isfinite(v) for v in vector):
        raise ValueError("Real BGE encoder warmup failed")
    del encoder
    bundle = load_bundle()
    save(args.case / "real-scorer.json", dict(loaded=True, backend="local", device="cpu",
         embedding_dim=1024, parser=python_parser_backend(), checkpoint_id=bundle.checkpoint_id,
         target_cov=bundle.target_cov, mock_scorer=False))
    del bundle
    # Hypercorn executes the unmodified official ASGI factory in this process.
    import asyncio
    from hypercorn.asyncio import serve
    from hypercorn.config import Config
    from parsec_brain.app import create_app
    config = Config(); config.bind = ["127.0.0.1:%d" % args.port]
    asyncio.run(serve(create_app(), config))


def mcp_recovery(case, fixture, outer, inner):
    """Prove the retrieve turn: Codex got the exact original back through caveman-mcp."""
    recovered = tool_output(outer[2]["request"], "call_retrieve")
    if recovered is None or fixture.decode() not in recovered:
        raise ValueError("Codex did not receive the original bytes from caveman_retrieve")
    exchanges = [json.loads(p.read_bytes()) for p in sorted((case / "mcp").glob("exchange-*.json"))]
    calls = [e for e in exchanges if e["request"].get("method") == "tools/call"]
    listed = [[t["name"] for t in e["reply"]["result"]["tools"]] for e in exchanges
              if e["request"].get("method") == "tools/list" and e["request"].get("id") != "efficiency-ready"]
    if (len(calls) != 1 or calls[0]["request"]["params"].get("name") != "caveman_retrieve"
            or not listed or any(names != ["caveman_retrieve"] for names in listed)):
        raise ValueError("Codex did not list and call exactly the one admitted Caveman tool")
    forwarded = tool_output(inner[outer[2]["inner_start"]]["request"], "call_retrieve")
    return dict(handle=calls[0]["request"]["params"]["arguments"].get("recovery_handle"),
                native_request_has_exact_original=True, mcp_exchanges=len(exchanges), listed_tools=listed[-1],
                upstream_recovered_output_recompressed=forwarded != recovered,
                upstream_recovered_output_handles=CCR_MARKER.findall(forwarded or ""))


def run_case(args, off):
    case = args.output / (args.method + ("-off" if off else "-on"))
    if case.exists():
        raise ValueError("Preserve previous diagnostic; choose a fresh output")
    case.mkdir(parents=True, mode=0o700)
    home, workspace = case / "home", case / "workspace"
    home.mkdir(mode=0o700); workspace.mkdir(mode=0o700)
    codex_home = home / ".codex"; codex_home.mkdir(mode=0o700)
    fixture = ("Project observation: the important target is frobnicator error code E712.\n"
        + "".join("Progress note %03d: the temporary worker checked a repeated debug status. "
                  "Routine background message for an irrelevant module, no additional action required.\n" % i
                  for i in range(120))
        + "FINAL ASSERTION: frobnicator error E712 requires switching the test adapter.\n").encode()
    save(case / "fixture.raw.stdout.bin", fixture)
    save(case / "fixture.raw.stderr.bin", b"offline-stderr-preserved\n")
    save(case / "fixture.executions.bin", b"")
    producer = workspace / "fixture-producer.py"
    producer.write_text("import pathlib,sys\nroot=pathlib.Path(" + repr(str(case)) + ")\n"
        "with (root/'fixture.executions.bin').open('ab') as f:f.write(b'run\\n')\n"
        "sys.stdout.buffer.write((root/'fixture.raw.stdout.bin').read_bytes())\n"
        "sys.stderr.buffer.write((root/'fixture.raw.stderr.bin').read_bytes())\n")
    command = shlex.join([sys.executable, str(producer)])
    errors, inner, outer, processes, logs = [], [], [], [], []
    env = dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), HOME=str(home), CODEX_HOME=str(codex_home),
               CODEX_API_KEY="offline-placeholder", CI="1", NO_COLOR="1", DO_NOT_TRACK="1",
               LANG="en_US.UTF-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    caveman, mcp_binary = args.method in CAVEMAN_METHODS, None
    mcp_on = args.method == "caveman-proxy-mcp" and not off
    retrieval, mcp = {}, None
    if caveman:
        mcp_binary = args.caveman_mcp_binary if args.method == "caveman-proxy-mcp" else None
        src_proof, models = dict(repository=CAVEMAN[0], commit=CAVEMAN[1], version=CAVEMAN[2],
                                 binary=str(args.caveman_binary), sha256=file_digest(args.caveman_binary),
                                 mcp_binary=str(mcp_binary) if mcp_binary else None,
                                 mcp_sha256=file_digest(mcp_binary) if mcp_binary else None), []
    else:
        env.update(HF_HOME=str(args.assets), HF_HUB_CACHE=str(args.assets / "hub"))
        src_proof, models = validate_assets(args.assets, args.method)
        root = Path(src_proof["root"])
    save(case / "provenance.json", dict(source=src_proof, models=models,
         codex_sha256=file_digest(args.codex), codex_version=CODEX_VERSION,
         checker_sha256=file_digest(__file__), mock_usage_excluded_from_benchmark=True))

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_POST(self):
            try:
                if self.path != "/v1/responses":
                    raise ValueError("Unexpected upstream endpoint " + self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                parsed = decode_request(raw, self.headers.get("Content-Encoding", ""))
                index = len(inner) + 1
                if index > 9:
                    raise ValueError("Offline mock exceeded admitted requests")
                if index == 1:
                    items = [dict(type="reasoning", id="rs_offline", summary=[],
                                  encrypted_content="offline-opaque-reasoning-fixture"),
                             dict(type="function_call", id="fc_offline", call_id="call_offline",
                        name="exec_command", arguments=json.dumps(dict(cmd=command, login=False,
                        shell="/bin/bash", yield_time_ms=1000, max_output_tokens=10000)), status="completed")]
                elif mcp_on and index == 2:
                    # The mock agent recovers what Caveman cut, as code mode exposes its MCP tool.
                    handles = CCR_MARKER.findall(tool_output(parsed, "call_offline") or "")
                    if not handles:
                        raise ValueError("Caveman did not cut the large tool output behind a ccr handle")
                    retrieval["handle"] = handles[-1]
                    items = [dict(type="custom_tool_call", id="ctc_offline", call_id="call_retrieve", name="exec",
                                  input=retrieve_script(handles[-1]), status="completed")]
                else:
                    items = [dict(type="message", id="msg_offline_%d" % index, role="assistant",
                        status="completed", content=[dict(type="output_text", text="OFFLINE_OK", annotations=[])])]
                resp = response(items, index)
                payload = sse(resp) if parsed.get("stream") else json.dumps(resp).encode()
                inner.append(dict(request=parsed, response=resp, wire_response=payload))
                save(case / ("forwarded-%02d.request.bin" % index), raw)
                save(case / ("forwarded-%02d.request.json" % index), parsed)
                save(case / ("forwarded-%02d.request.headers.json" % index), dict(self.headers))
                save(case / ("forwarded-%02d.response.bin" % index), payload)
                save(case / ("forwarded-%02d.response.json" % index), resp)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if parsed.get("stream") else "application/json")
                self.send_header("Content-Length", str(len(payload))); self.end_headers()
                # Deliberate chunk boundaries exercise streaming transport, not only JSON replay.
                for begin in range(0, len(payload), 137):
                    self.wfile.write(payload[begin:begin + 137]); self.wfile.flush()
            except Exception as exc:
                errors.append("upstream: " + repr(exc)); self.send_error(400)

        def do_GET(self):
            self.send_error(404)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    t = threading.Thread(target=upstream.serve_forever, daemon=True); t.start()
    up_url = "http://127.0.0.1:%d" % upstream.server_address[1]
    proxy_port, brain_port = port(), port()
    if caveman:
        save(case / "dependencies.freeze.txt", arm_module().caveman_identity(args.caveman_binary, mcp_binary))
    else:
        python = args.headroom_python if args.method == "headroom" else args.brain_python
        freeze = subprocess.run([str(python), "-m", "pip", "freeze", "--all"], capture_output=True, check=True)
        save(case / "dependencies.freeze.txt", freeze.stdout)
        base_args = [str(python), str(Path(__file__).resolve()), "worker", "--method", args.method,
                     "--case", str(case), "--port", str(proxy_port), "--upstream", up_url]
    try:
        if args.method == "headroom":
            env.update(HEADROOM_OFFLINE="1", HEADROOM_KOMPRESS_BACKEND="onnx_cpu", HEADROOM_HF_PIN="1")
            # Use the source-built wheel so its required Rust core is present.
            # The worker compares all installed Python bytes against the pin.
            if off:
                base_args.append("--off")
            log = (case / "proxy.log").open("wb"); logs.append(log)
            proc = subprocess.Popen(base_args, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append(proc)
            wait_ready("http://127.0.0.1:%d/health" % proxy_port, proc)
            endpoint = "http://127.0.0.1:%d/v1/responses" % proxy_port
        elif caveman:
            # The arm's private-process environment, not the Codex fixture's.
            cave_home = case / "caveman-home"; cave_home.mkdir(mode=0o700)
            cave_env = dict(PATH="/usr/bin:/bin", HOME=str(cave_home), LANG="C.UTF-8", NO_COLOR="1", CI="1",
                            DO_NOT_TRACK="1", **caveman_launch(cave_home, proxy_port, up_url, args.method, off))
            log = (case / "proxy.log").open("wb"); logs.append(log)
            proc = subprocess.Popen([str(args.caveman_binary), "serve"], env=cave_env,
                                    stdout=log, stderr=subprocess.STDOUT)
            processes.append(proc)
            wait_ready("http://127.0.0.1:%d/health/live" % proxy_port, proc)
            if b"forcing record pass-through" in (case / "proxy.log").read_bytes():
                raise ValueError("Caveman CCR store unavailable; record pass-through is not a treatment")
            if mcp_binary:  # Off keeps the same agent surface; only the proxy mode differs.
                arm = arm_module()
                mcp = arm.CavemanMcp(mcp_binary, arm.mcp_env(cave_env), case / "mcp", "127.0.0.1")
            save(case / "real-scorer.json", dict(loaded=True, mock_scorer=False, recovery=mcp.url if mcp else "none",
                 backend="caveman engine (deterministic, in-process)", mode=cave_env["CAVEMAN_MODE"]))
            endpoint = "http://127.0.0.1:%d/w/codex/v1/responses" % proxy_port
        else:
            curator = next(r for r in models if r["name"] == "curator")
            bge = next(r for r in models if r["name"] == "bge")
            env.update(PYTHONPATH=str(root / "packages/brain/src"), PARSEC_CKPT=curator["path"],
                PARSEC_EMBED_BACKEND="local", PARSEC_EMBED_MODEL_DIR=str(Path(bge["path"]).parent),
                PARSEC_EMBED_DEVICE="cpu", PARSEC_TORCH_THREADS="4", PARSEC_PLATFORM_URL="",
                PARSEC_BRAIN_KEY="offline-brain-placeholder", PARSEC_BRAIN_CONTRACT="v2",
                PARSEC_OPENAI_UPSTREAM=up_url, PARSEC_UPSTREAM=up_url,
                PARSEC_CHATGPT_UPSTREAM=up_url, PARSEC_INSTALL_REPORT="0",
                PARSEC_BRAIN_URL="http://127.0.0.1:%d" % brain_port,
                PARSEC_PROXY_PORT=str(proxy_port))
            if off:
                env["PARSEC_FREEZE"] = "off"
            else:
                log = (case / "brain.log").open("wb"); logs.append(log)
                brain_args = base_args.copy(); brain_args[brain_args.index("--port") + 1] = str(brain_port)
                brain = subprocess.Popen(brain_args, env=env, stdout=log, stderr=subprocess.STDOUT)
                processes.append(brain)
                before = wait_ready(env["PARSEC_BRAIN_URL"] + "/health", brain)
                save(case / "brain.before.json", before)
                save(case / "brain.bundle.json", get_json(env["PARSEC_BRAIN_URL"] + "/v1/bundle",
                     {"Authorization": "Bearer offline-brain-placeholder"}))
            log = (case / "proxy.log").open("wb"); logs.append(log)
            proc = subprocess.Popen([str(args.assets / "parsec"), "proxy"], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            processes.append(proc)
            wait_ready("http://127.0.0.1:%d/health" % proxy_port, proc)
            endpoint = "http://127.0.0.1:%d/openai/v1/responses" % proxy_port
        loopback(endpoint)

        class Ingress(BaseHTTPRequestHandler):
            def log_message(self, *unused):
                pass

            def do_POST(self):
                try:
                    if self.path != "/v1/responses":
                        raise ValueError("Unexpected native endpoint " + self.path)
                    raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    parsed = decode_request(raw, self.headers.get("Content-Encoding", ""))
                    index = len(outer) + 1
                    before = len(inner)
                    save(case / ("native-%02d.request.bin" % index), raw)
                    save(case / ("native-%02d.request.json" % index), parsed)
                    save(case / ("native-%02d.request.headers.json" % index), dict(self.headers))
                    drop = ("host", "content-length", "connection", "accept-encoding")
                    if caveman:
                        drop += ("authorization",)  # ProxyGatewayAdapter's front never forwards it.
                    headers = {k: v for k, v in self.headers.items() if k.lower() not in drop}
                    opener = loopback_opener()
                    with opener.open(urllib.request.Request(endpoint, data=raw, headers=headers), timeout=120) as r:
                        content_type = r.headers.get("Content-Type", "")
                        status = r.status
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        # Capture actual client stream without adding whole-response buffering.
                        self.send_header("Connection", "close"); self.end_headers()
                        chunks = []
                        while True:
                            chunk = r.read1(256)
                            if not chunk:
                                break
                            chunks.append(chunk); self.wfile.write(chunk); self.wfile.flush()
                    payload = b"".join(chunks)
                    save(case / ("native-%02d.response.bin" % index), payload)
                    outer.append(dict(request=parsed, response=payload, inner_start=before, inner_end=len(inner),
                                      status=status, content_type=content_type))
                except Exception as exc:
                    errors.append("ingress: " + repr(exc)); self.send_error(502)

            def do_GET(self):
                self.send_error(404)

        tap = ThreadingHTTPServer(("127.0.0.1", 0), Ingress)
        tap_thread = threading.Thread(target=tap.serve_forever, daemon=True); tap_thread.start()
        config = ('model = "gpt-6.1-sol"\nmodel_provider = "offline"\nmodel_reasoning_effort = "medium"\n'
            'web_search = "disabled"\n[model_providers.offline]\nname = "Offline proxy diagnostic"\n'
            'base_url = "http://127.0.0.1:%d/v1"\nwire_api = "responses"\n' % tap.server_address[1]
            + 'env_key = "CODEX_API_KEY"\nrequires_openai_auth = false\nsupports_websockets = false\n'
            'request_max_retries = 0\nstream_max_retries = 0\n') + (arm_module().mcp_block(mcp.url) if mcp else "")
        save(codex_home / "config.toml", config.encode())
        native_args = [str(args.codex), "exec", "--dangerously-bypass-approvals-and-sandbox",
                       "--skip-git-repo-check", "--json"]
        prompts = ["This is an offline protocol diagnostic. Run the supplied shell tool once then reply OFFLINE_OK."]
        prompts.extend("Continue: the only relevant target is frobnicator error E712. Reply OFFLINE_OK, no tool call."
                       for _ in range(5))
        thread_id = None
        native_exit_codes = []
        try:
            for turn, prompt in enumerate(prompts):
                argv = native_args + ["-"] if turn == 0 else native_args + ["resume", thread_id, "-"]
                proc = subprocess.run(argv, cwd=workspace, env=env, input=prompt.encode(),
                                      capture_output=True, timeout=150)
                native_exit_codes.append(proc.returncode)
                save(case / ("native-turn-%02d.stdout.bin" % turn), proc.stdout)
                save(case / ("native-turn-%02d.stderr.bin" % turn), proc.stderr)
                if proc.returncode:
                    raise ValueError("Native Codex fixture failed at turn%d" % turn)
                if turn == 0:
                    events = [json.loads(r) for r in proc.stdout.splitlines() if r.strip()]
                    ids = [r["thread_id"] for r in events if r.get("type") == "thread.started"]
                    if len(ids) != 1:
                        raise ValueError("Native session thread was not retained")
                    thread_id = ids[0]
        finally:
            tap.shutdown(); tap.server_close(); tap_thread.join(timeout=5)
        expected = 8 if mcp_on else 7  # The retrieve turn adds one generation.
        if errors or len(inner) != expected or len(outer) != expected:
            raise ValueError("Native transport/capture request count mismatch: " + repr(errors))
        if (case / "fixture.executions.bin").read_bytes() != b"run\n":
            raise ValueError("Original command did not execute exactly once")
        original_outputs = [r["output"] for r in outer[1]["request"]["input"]
                            if r.get("type") == "function_call_output" and r.get("call_id") == "call_offline"]
        if len(original_outputs) != 1 or fixture.decode() not in original_outputs[0]:
            raise ValueError("Native fixture was truncated before the proxy")
        checks = []
        for captured in outer:
            if captured["inner_end"] - captured["inner_start"] != 1:
                raise ValueError("Unexpected hidden proxy generation/retry (retained for audit)")
            forwarded = inner[captured["inner_start"]]
            check = compare_requests(captured["request"], forwarded["request"], args.method, off)
            check.update(completion_equivalent(forwarded["response"], captured["response"]))
            checks.append(check)
        history = verify_frozen_tool_history([r["request"] for r in inner])
        scorer = json.loads((case / "real-scorer.json").read_bytes()) if not off else None
        if args.method == "parsec" and not off:
            after = get_json(env["PARSEC_BRAIN_URL"] + "/health")
            save(case / "brain.after.json", after)
            if after["fail_opens"] or after["requests"] <= before["requests"] + 1:
                raise ValueError("Real brain did not score or failed open")
        recovery = mcp_recovery(case, fixture, outer, inner) if mcp_on else None
        if recovery is not None and recovery["handle"] != retrieval["handle"]:
            raise ValueError("caveman_retrieve was called with a different handle")
        report = dict(method=args.method, compression_off=off, verified=True,
            native_codex_version=CODEX_VERSION, native_session_reused=True, native_exit_codes=native_exit_codes,
            original_and_forwarded_requests_preserved=True, original_full_tool_bytes_preserved=True,
            independently_observed_tool_executions=1, request_checks=checks, cache_history=history,
            real_local_scorer=scorer, compression_exercised=any(c.get("changed_tool_outputs") for c in checks),
            mcp_recovery=recovery,
            actual_paid_provider_requests=0, mock_usage_excluded_from_benchmark=True,
            semantic_response_cache_disabled=True, arm_readiness_changed=False,
            limitations=["Mock model answers do not establish task quality, cost savings or provider cache hits.",
                         "macOS native wire check does not prove Linux pinned-container compatibility.",
                         "Raw-output restoration/CCR retrieval re-drive not exercised by this fixture.",
                         "Headroom can buffer JSON and reconstruct SSE when CCR tools are injected; this path is separate.",
                         "Headroom also compresses native tool descriptions; task interfaces/schemas remain unchanged."]
                        + (["Caveman compresses Codex streams only when the agent carries the caveman_retrieve MCP "
                            "tool (or CAVEMAN_RECOVERY=mcp is truthfully set); neither is the case here."]
                           if args.method == "caveman-proxy" else [])
                        + (["Code-mode recovery returns through exec's custom_tool_call_output, which Caveman treats "
                            "as a fresh live tool output; see upstream_recovered_output_recompressed."]
                           if args.method == "caveman-proxy-mcp" else []))
        save(case / "report.json", report)
        return report
    except Exception as exc:
        save(case / "failure.json", dict(verified=False, error=repr(exc), server_errors=errors,
                                         actual_paid_provider_requests=0, arm_readiness_changed=False))
        raise
    finally:
        upstream.shutdown(); upstream.server_close(); t.join(timeout=5)
        if mcp is not None:
            mcp.close()
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=5)
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--assets", type=Path, help="prepared assets (headroom, parsec)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--codex", type=Path, required=True)
    p.add_argument("--headroom-python", type=Path)
    p.add_argument("--brain-python", type=Path)
    p.add_argument("--caveman-binary", type=Path)
    p.add_argument("--caveman-mcp-binary", type=Path)
    p = sub.add_parser("worker")
    p.add_argument("--method", choices=SOURCES, required=True)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream", required=True)
    p.add_argument("--off", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "worker":
        headroom_worker(args) if args.method == "headroom" else brain_worker(args)
    else:
        args.output = args.output.resolve(); args.codex = args.codex.resolve()
        if args.method in CAVEMAN_METHODS:
            binaries = ["caveman_binary"] + (["caveman_mcp_binary"] if args.method == "caveman-proxy-mcp" else [])
            for name in binaries:
                if getattr(args, name) is None or not os.access(getattr(args, name), os.X_OK):
                    parser.error("Provide the built --" + name.replace("_", "-"))
                setattr(args, name, getattr(args, name).resolve())
        else:
            python = args.headroom_python if args.method == "headroom" else args.brain_python
            if python is None or not python.is_file() or args.assets is None:
                parser.error("Provide --assets and the prepared method's dependency Python interpreter")
            args.assets = args.assets.resolve()
        version = subprocess.run([str(args.codex), "--version"], capture_output=True, check=True).stdout.decode().strip()
        if version != CODEX_VERSION:
            raise ValueError("Diagnostic requires exact official Codex0.162.0")
        reports = [run_case(args, True), run_case(args, False)]
        save(args.output / "summary.json", dict(verified=all(r["verified"] for r in reports),
             reports=reports, actual_paid_provider_requests=0, mock_usage_excluded_from_benchmark=True))
        print(json.dumps(dict(verified=True, method=args.method, output=str(args.output),
                             actual_paid_provider_requests=0)))


if __name__ == "__main__":
    main()
