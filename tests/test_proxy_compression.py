"""Pure offline transport/provenance checks; no models, installs or networking."""

import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("proxy_check", Path(__file__).resolve().parents[1]
                                             / "scripts/check-proxy-compression.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class ProxyCompressionTests(unittest.TestCase):
    def request(self):
        return dict(model="gpt-6.1-sol", reasoning=dict(effort="medium"), stream=True,
                    prompt_cache_key="same-thread", max_output_tokens=1000,
                    input=[dict(type="reasoning", id="opaque", encrypted_content="SECRET_OPAQUE"),
                           dict(type="function_call", call_id="call", id="fc", name="exec_command",
                                arguments='{"cmd":"python3 test.py"}'),
                           dict(type="function_call_output", call_id="call", output="FULL TOOL BYTES"),
                           dict(role="user", content="Next task")])

    def test_loopback_refuses_remote_auth_and_redirect_parameters(self):
        self.assertEqual(CHECK.loopback("http://127.0.0.1:1234/v1/responses"),
                         "http://127.0.0.1:1234/v1/responses")
        for url in ("https://127.0.0.1:1234/v1", "http://localhost:1234/v1",
                    "http://api.openai.com:80/v1", "http://user:pass@127.0.0.1:1",
                    "http://127.0.0.1:1234/v1?redirect=remote", "http://127.0.0.1/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                CHECK.loopback(url)

    def test_compression_off_checks_whole_request_and_gzip(self):
        original = self.request()
        raw = json.dumps(original).encode()
        self.assertEqual(CHECK.decode_request(gzip.compress(raw), "gzip"), original)
        CHECK.compare_requests(original, copy.deepcopy(original), "headroom", off=True)
        changed = copy.deepcopy(original); changed["input"][2]["output"] = "SHORT"
        with self.assertRaises(ValueError):
            CHECK.compare_requests(original, changed, "headroom", off=True)

    def test_context_rewrite_cannot_change_model_effort_opaque_or_item_identity(self):
        original = self.request()
        short = copy.deepcopy(original); short["input"][2]["output"] = "SHORT"
        result = CHECK.compare_requests(original, short, "parsec")
        self.assertEqual(result["changed_tool_outputs"], 1)
        self.assertEqual(result["tool_changes"][0]["original_bytes"], 15)
        changes = [dict(model="different"), dict(reasoning=dict(effort="high")),
                   dict(prompt_cache_key="different"), dict(max_output_tokens=10)]
        for fields in changes:
            bad = copy.deepcopy(short); bad.update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                CHECK.compare_requests(original, bad, "headroom")
        for mutate in (lambda r: r["input"][0].update(encrypted_content="changed"),
                       lambda r: r["input"].pop(0),
                       lambda r: r["input"][1].update(arguments="{}"),
                       lambda r: r["input"][2].update(call_id="other"),
                       lambda r: r["input"][3].update(content="changed")):
            bad = copy.deepcopy(short); mutate(bad)
            with self.assertRaises(ValueError):
                CHECK.compare_requests(original, bad, "parsec")

    def test_only_headroom_can_use_disclosed_ccr_buffering(self):
        original = self.request(); rewritten = copy.deepcopy(original); rewritten["stream"] = False
        self.assertFalse(CHECK.compare_requests(original, rewritten, "headroom")["upstream_stream"])
        with self.assertRaises(ValueError):
            CHECK.compare_requests(original, rewritten, "parsec")

    def test_headroom_tool_description_compression_preserves_native_schema(self):
        original = self.request()
        original["input"].insert(0, dict(type="additional_tools", id="native-tools", role="developer",
            tools=[dict(type="function", name="exec_command", description="A very long description",
                        parameters=dict(type="object", properties=dict(cmd=dict(type="string"))))]))
        rewritten = copy.deepcopy(original)
        rewritten["input"][0]["tools"][0]["description"] = "Short description"
        self.assertEqual(CHECK.compare_requests(original, rewritten, "headroom")
                         ["native_tool_description_items_changed"], 1)
        rewritten["input"][0]["tools"][0]["parameters"]["properties"]["cmd"]["type"] = "number"
        with self.assertRaises(ValueError):
            CHECK.compare_requests(original, rewritten, "headroom")
        rewritten = copy.deepcopy(original)
        original["input"][0]["tools"][0]["parameters"]["properties"]["description"] = dict(type="string")
        with self.assertRaises(ValueError):
            CHECK.compare_requests(original, rewritten, "headroom")

    def test_caveman_may_rewrite_only_input_content(self):
        original = self.request()
        short = copy.deepcopy(original); short["input"][2]["output"] = "SHORT <<ccr:handle>>"
        self.assertEqual(CHECK.compare_requests(original, short, "caveman-proxy")["changed_tool_outputs"], 1)
        for fields in (dict(instructions="added"), dict(tools=[]), dict(stream=False),
                       dict(prompt_cache_key="caveman-key")):
            bad = copy.deepcopy(short); bad.update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                CHECK.compare_requests(original, bad, "caveman-proxy")

    def test_caveman_smoke_launches_through_the_arm_code(self):
        from efficiency_bench import proxy_arm
        self.assertIs(CHECK.arm_module(), proxy_arm)
        self.assertEqual(CHECK.CAVEMAN_METHODS, proxy_arm.CAVEMAN_METHODS)
        self.assertEqual(CHECK.CAVEMAN[:2], ("JuliusBrussee/caveman", proxy_arm.PINS["caveman-proxy-mcp"][1]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ("on", "off", "mcp", "remote"):
                (root / name).mkdir()
            on = CHECK.caveman_launch(root / "on", 4100, "http://127.0.0.1:4200", "caveman-proxy", False)
            self.assertEqual((on["CAVEMAN_MODE"], on["CAVEMAN_RECOVERY"], on["CAVEMAN_LISTEN"]),
                             ("compress", "", "127.0.0.1:4100"))
            config = json.loads(Path(on["CAVEMAN_CONFIG"]).read_bytes())
            self.assertEqual(config["providers"]["openai"]["base_url"], "http://127.0.0.1:4200")
            self.assertEqual(on["CAVEMAN_CCR_DB"], str(root / "on/.caveman/ccr.db"))
            off = CHECK.caveman_launch(root / "off", 4101, "http://127.0.0.1:4200", "caveman-proxy-mcp", True)
            self.assertEqual((off["CAVEMAN_MODE"], off["CAVEMAN_RECOVERY"]), ("record", "mcp"))
            mcp = CHECK.caveman_launch(root / "mcp", 4102, "http://127.0.0.1:4200", "caveman-proxy-mcp", False)
            self.assertEqual((mcp["CAVEMAN_MODE"], mcp["CAVEMAN_RECOVERY"]), ("compress", "mcp"))
            self.assertEqual(proxy_arm.mcp_env(dict(mcp, PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME="/h")),
                             dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME="/h", CAVEMAN_HOME=mcp["CAVEMAN_HOME"],
                                  CAVEMAN_CCR_DB=mcp["CAVEMAN_CCR_DB"]))
            with self.assertRaises(ValueError):
                CHECK.caveman_launch(root / "remote", 4103, "https://api.openai.com", "caveman-proxy", False)

    def test_retrieve_turn_reads_ccr_handles_and_code_mode_outputs(self):
        handle = "ccr_" + "0123456789abcdef" * 2
        request = dict(input=[dict(type="function_call_output", call_id="call_offline",
                                   output="short\n<<ccr:%s>>" % handle),
                              dict(type="custom_tool_call_output", call_id="call_retrieve",
                                   output=[dict(type="input_text", text="FULL "), dict(type="input_text", text="BYTES")])])
        self.assertEqual(CHECK.CCR_MARKER.findall(CHECK.tool_output(request, "call_offline")), [handle])
        self.assertEqual(CHECK.tool_output(request, "call_retrieve"), "FULL BYTES")
        self.assertIsNone(CHECK.tool_output(request, "missing"))
        script = CHECK.retrieve_script(handle)
        self.assertIn('tools.mcp__caveman__caveman_retrieve({recovery_handle: "%s"})' % handle, script)
        self.assertIn("text(", script)
        item = dict(type="custom_tool_call", id="ctc", call_id="call_retrieve", name="exec", input=script,
                    status="completed")
        rows, result = CHECK.parse_sse(CHECK.sse(CHECK.response([item], 2)))
        self.assertEqual(result["output"], [item])
        self.assertEqual([r["input"] for r in rows if r["type"] == "response.custom_tool_call_input.done"], [script])

    def test_caveman_rewrite_of_a_code_mode_output_is_recorded_with_its_handle(self):
        original = self.request()
        original["input"] += [dict(type="custom_tool_call", call_id="exec1", id="ctc", name="exec", input="text(1)"),
                              dict(type="custom_tool_call_output", call_id="exec1",
                                   output=[dict(type="input_text", text="LONG OUTPUT")])]
        rewritten = copy.deepcopy(original)
        rewritten["input"][-1]["output"] = [dict(type="input_text", text="SHORT\n<<ccr:ccr_%s>>" % ("a" * 32))]
        change = CHECK.compare_requests(original, rewritten, "caveman-proxy-mcp")["tool_changes"][0]
        self.assertEqual((change["type"], change["ccr_handles"]), ("custom_tool_call_output", ["ccr_" + "a" * 32]))
        for mutate in (lambda r: r["input"][-2].update(input="text(2)"),
                       lambda r: r["input"][-1].update(output="flattened")):
            bad = copy.deepcopy(rewritten); mutate(bad)
            with self.assertRaises(ValueError):
                CHECK.compare_requests(original, bad, "caveman-proxy-mcp")

    def test_native_completed_sse_preserves_tool_arguments_and_usage(self):
        item = dict(type="function_call", id="fc", call_id="call", name="exec_command",
                    arguments='{"cmd":"echo hello"}', status="completed")
        response = CHECK.response([item], 1)
        stream = CHECK.sse(response)
        rows, result = CHECK.parse_sse(stream)
        self.assertEqual(result, response)
        self.assertEqual(len([r for r in rows if r["type"] == "response.function_call_arguments.done"]), 1)
        CHECK.completion_equivalent(response, stream)
        with self.assertRaises(ValueError):
            CHECK.parse_sse(stream.replace(b"response.function_call_arguments.done", b"response.unused"))
        changed = copy.deepcopy(response); changed["usage"]["input_tokens_details"]["cached_tokens"] = 0
        with self.assertRaises(ValueError):
            CHECK.completion_equivalent(changed, stream)

    def test_truncated_duplicate_missing_item_or_usage_sse_is_rejected(self):
        response = CHECK.response([dict(type="message", id="msg", role="assistant", status="completed",
                    content=[dict(type="output_text", text="OK", annotations=[])])], 1)
        raw = CHECK.sse(response)
        for invalid in (raw[:raw.index(b"event: response.completed")], raw + raw,
                        raw.replace(b'"total_tokens": 12', b'"other": 12'),
                        raw.replace(b"response.output_item.done", b"response.unused")):
            with self.assertRaises(ValueError):
                CHECK.parse_sse(invalid)

    def test_cache_history_allows_one_deferred_birth_cut_then_requires_stability(self):
        original = self.request(); short = copy.deepcopy(original); short["input"][2]["output"] = "SHORT"
        result = CHECK.verify_frozen_tool_history([original, original, short, short])
        self.assertEqual(result["first_curation_transitions"], 1)
        self.assertFalse(result["provider_cache_hit_claim"])
        with self.assertRaises(ValueError):
            CHECK.verify_frozen_tool_history([original, short, original])

    def test_source_proof_compares_actual_pinned_archive_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / "source"; source.mkdir()
            payload = b"pinned upstream source\n"
            (source / "module.py").write_bytes(payload)
            archive = root / "archive.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                info = tarfile.TarInfo("headroom-pinned/module.py"); info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            proof = CHECK.source_proof("headroom", source, archive)
            self.assertEqual(proof["files"][0]["sha256"], hashlib.sha256(payload).hexdigest())
            (source / "module.py").write_bytes(b"unreviewed change")
            with self.assertRaises(ValueError):
                CHECK.source_proof("headroom", source, archive)

    def test_hf_asset_rejects_silent_model_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"; payload = b"REAL IMMUTABLE WEIGHTS"; path.write_bytes(payload)
            lfs = dict(size=len(payload), lfs=dict(sha256=hashlib.sha256(payload).hexdigest()))
            CHECK.verify_hf_file(path, lfs)
            blob = hashlib.sha1(("blob %d\0" % len(payload)).encode() + payload).hexdigest()
            CHECK.verify_hf_file(path, dict(size=len(payload), blobId=blob))
            path.write_bytes(b"FAKE IMMUTABLE WEIGHTS")
            with self.assertRaises(ValueError):
                CHECK.verify_hf_file(path, lfs)


if __name__ == "__main__":
    unittest.main()
