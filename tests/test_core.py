"""Unit tests for the parts of Home Plate that do not need a GPU, a model or the network.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from homeplate import catalog, gguf, hardware, install, mcp_server, report  # noqa: E402
from homeplate.evaluate import extrapolate_image, solve_max_ctx, stt_score, wer  # noqa: E402
from homeplate.logic import quality_prior, suggest_downloads  # noqa: E402
from homeplate.runtimes.text import ollama_store_models  # noqa: E402
from homeplate.tasks import TASKS, resolve  # noqa: E402
from homeplate.validate import stt_pick_agreement  # noqa: E402

GB = 1024 ** 3


# ------------------------------------------------------------------ a tiny synthetic GGUF writer

def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    out = _s(key.encode())
    if isinstance(value, str):
        return out + struct.pack("<I", 8) + _s(value.encode())
    if isinstance(value, bool):
        return out + struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, float):
        return out + struct.pack("<I", 6) + struct.pack("<f", value)
    return out + struct.pack("<I", 4) + struct.pack("<I", value)


def write_gguf(path: Path, meta: dict, tensors: list) -> None:
    """tensors: (name, dims, ggml_type)."""
    body = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    for k, v in meta.items():
        body += _kv(k, v)
    for name, dims, ttype in tensors:
        body += _s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        body += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    path.write_bytes(body + b"\0" * 64)


LLAMA_META = {
    "general.architecture": "llama", "general.name": "Tiny Test 1B", "general.file_type": 15,
    "llama.block_count": 4, "llama.context_length": 32768, "llama.embedding_length": 256,
    "llama.attention.head_count": 8, "llama.attention.head_count_kv": 2,
    "tokenizer.chat_template": "{% if tools %}<tools>{{ tools }}</tools> reply with <tool_call>{% endif %}{{ messages }}",
}
LLAMA_TENSORS = [("token_embd.weight", [256, 1000], 12), ("blk.0.attn_q.weight", [256, 256], 12),
                 ("blk.0.ffn_up.weight", [256, 1024], 14), ("output_norm.weight", [256], 0)]


class GgufTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_header_and_counts_tensor_bytes(self):
        p = self.dir / "tiny-Q4_K_M.gguf"
        write_gguf(p, LLAMA_META, LLAMA_TENSORS)
        g = gguf.read_gguf(str(p))
        self.assertEqual(g["meta"]["general.architecture"], "llama")
        self.assertEqual(g["meta"]["llama.attention.head_count_kv"], 2)
        q4k = next(t for t in g["tensors"] if t["name"] == "token_embd.weight")
        self.assertEqual(q4k["bytes"], 256 * 1000 // 256 * 144)  # Q4_K: 144 bytes per 256 weights
        f32 = next(t for t in g["tensors"] if t["name"] == "output_norm.weight")
        self.assertEqual(f32["bytes"], 256 * 4)

    def test_summary_finds_tool_template_and_kv_cost(self):
        p = self.dir / "tiny-Q4_K_M.gguf"
        write_gguf(p, LLAMA_META, LLAMA_TENSORS)
        s = gguf.inspect(str(p))
        self.assertIsNotNone(s)
        self.assertEqual(s["kind"], "text")
        self.assertEqual(s["context_length"], 32768)
        self.assertEqual(s["quant"], "Q4_K_M")
        self.assertTrue(s["caps_template"]["tools"])
        self.assertGreater(s["kv_bytes_per_token"], 0)

    def test_template_without_tools_is_flagged(self):
        meta = dict(LLAMA_META, **{"tokenizer.chat_template": "{{ messages }}"})
        p = self.dir / "notools.gguf"
        write_gguf(p, meta, LLAMA_TENSORS)
        self.assertFalse(gguf.inspect(str(p))["caps_template"]["tools"])

    def test_not_gguf(self):
        p = self.dir / "fake.gguf"
        p.write_bytes(b"NOPE" + b"\0" * 32)
        with self.assertRaises(ValueError):
            gguf.read_gguf(str(p))
        self.assertIsNone(gguf.inspect(str(p)))


class OllamaStoreTests(unittest.TestCase):
    def test_manifest_blobs_template_and_missing_blob(self):
        with tempfile.TemporaryDirectory() as t:
            store = Path(t)
            blobs = store / "blobs"
            blobs.mkdir()
            weights = blobs / "w.tmp"
            write_gguf(weights, LLAMA_META, LLAMA_TENSORS)
            wd = "sha256:" + hashlib.sha256(weights.read_bytes()).hexdigest()
            weights.rename(blobs / wd.replace(":", "-"))
            tmpl = b"{{ if .Tools }}tools{{ end }}{{ .Prompt }}"
            td = "sha256:" + hashlib.sha256(tmpl).hexdigest()
            (blobs / td.replace(":", "-")).write_bytes(tmpl)
            params = b'{"num_ctx": 8192}'
            pd = "sha256:" + hashlib.sha256(params).hexdigest()
            (blobs / pd.replace(":", "-")).write_bytes(params)
            mdir = store / "manifests" / "registry.ollama.ai" / "library" / "tiny"
            mdir.mkdir(parents=True)
            (mdir / "1b").write_text(json.dumps({"layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": wd, "size": 100},
                {"mediaType": "application/vnd.ollama.image.template", "digest": td},
                {"mediaType": "application/vnd.ollama.image.params", "digest": pd}]}))
            (mdir / "broken").write_text(json.dumps({"layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "0" * 64, "size": 5}]}))
            models = {m["name"]: m for m in ollama_store_models(store)}
            ok = models["tiny:1b"]
            self.assertEqual(ok["status"], "ok")
            self.assertTrue(ok["caps_declared"]["tools"])
            self.assertEqual(ok["params_override"], {"num_ctx": 8192})
            self.assertEqual(ok["gguf"]["context_length"], 32768)
            bad = models["tiny:broken"]
            self.assertEqual(bad["status"], "broken")
            self.assertIn("missing", bad["problems"][0])


class HardwareTests(unittest.TestCase):
    def test_nvidia_smi_parsing(self):
        out = "0, NVIDIA GeForce RTX 3090, 24576, 7134, 17191, 621.14, 8.6\n1, NVIDIA RTX A2000, 6144, 100, 6044, 621.14, 8.6\n"
        with mock.patch.object(hardware, "which", return_value="nvidia-smi"), \
                mock.patch.object(hardware, "run", return_value=(0, out, "")):
            gpus, note = hardware.nvidia_gpus()
        self.assertIsNone(note)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["vram_total_bytes"], 24576 * 1024 ** 2)
        self.assertEqual(gpus[0]["vram_free_bytes"], 17191 * 1024 ** 2)
        self.assertEqual(gpus[0]["bandwidth_gbs"], 936)
        self.assertEqual(gpus[1]["index"], 1)

    def test_failing_nvidia_smi_means_no_gpu(self):
        with mock.patch.object(hardware, "which", return_value="nvidia-smi"), \
                mock.patch.object(hardware, "run", return_value=(9, "", "NVIDIA-SMI has failed")):
            gpus, note = hardware.nvidia_gpus()
        self.assertEqual(gpus, [])
        self.assertIn("unusable", note)

    def test_usable_vram_uses_free_memory(self):
        hw = {"gpus": [{"name": "X", "backend": "cuda", "vram_total_bytes": 24 * GB, "vram_free_bytes": 16 * GB}]}
        usable, why = hardware.usable_vram(hw, GB)
        self.assertEqual(usable, 15 * GB)
        self.assertIn("free", why)


class FragmentTests(unittest.TestCase):
    def test_round_trip_and_no_paths(self):
        r = {"task": "chat", "hardware": {"gpu": "GPU", "vram_total_gb": 24.0, "vram_usable_gb": 15.8, "ram_gb": 32, "os": "Linux 6"},
             "ranked": [{"name": "m.gguf", "verdict": "verified", "measured": {"tps": 50.1, "max_ctx": 32768},
                         "estimated": {}, "reasons": ["fits"], "path": "C:/Users/someone/models/m.gguf"}]}
        frag = report.fragment(r)
        self.assertNotIn("=", frag)
        data = report.decode_fragment(frag)
        self.assertEqual(data["r"][0], ["chat", "m.gguf", "verified", 32768, 50.1, 1, "fits"])
        self.assertNotIn("someone", json.dumps(data))


class McpTests(unittest.TestCase):
    def test_initialize_list_and_dry_install(self):
        init = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        names = {t["name"] for t in mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]}
        self.assertEqual(names, {"detect", "pick", "best_for_task", "measure", "install", "catalog_search", "validate"})
        self.assertIsNone(mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        with mock.patch.object(install, "get", return_value={"status": "dry_run"}) as g:
            res = mcp_server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "install", "arguments": {"task": "chat"}}})
        self.assertFalse(res["result"]["isError"])
        self.assertTrue(g.call_args.kwargs["dry_run"], "install must not download without confirm=true")

    def test_best_for_task_from_bundled_catalog(self):
        with mock.patch.object(catalog, "load", return_value=catalog._seed()):
            res = mcp_server.call_tool("best_for_task", {"task": "chat", "vram_gb": 24, "ram_gb": 32})
        self.assertTrue(res["estimates_only"])
        self.assertTrue(res["models"])
        self.assertEqual(res["models"][0]["verdict"], "fits")

    def test_stdio_framing(self):
        out = io.StringIO()
        mcp_server.serve(io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\nnot json\n'), out)
        lines = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual(lines[0]["result"], {})
        self.assertEqual(lines[1]["error"]["code"], -32700)


class _FakeResponse(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class InstallSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = b"weights" * 1000
        self.sha = hashlib.sha256(self.data).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def _download(self, sha, dest):
        with mock.patch.object(install.urllib.request, "urlopen", return_value=_FakeResponse(self.data)):
            return install.download_verified("https://huggingface.co/a/b/resolve/x/m.gguf", dest, sha, len(self.data))

    def test_hash_mismatch_is_refused_and_removed(self):
        dest = self.dir / "m.gguf"
        with self.assertRaises(install.InstallRefused):
            self._download("0" * 64, dest)
        self.assertFalse(dest.exists())
        self.assertFalse((self.dir / "m.gguf.part").exists())

    def test_good_hash_installs(self):
        dest = self.dir / "m.gguf"
        r = self._download(self.sha, dest)
        self.assertEqual(r["sha256"], self.sha)
        self.assertEqual(dest.read_bytes(), self.data)

    def test_never_overwrites(self):
        dest = self.dir / "m.gguf"
        dest.write_bytes(b"mine")
        with self.assertRaises(install.InstallRefused):
            self._download(self.sha, dest)
        self.assertEqual(dest.read_bytes(), b"mine")

    def test_only_official_hosts(self):
        with self.assertRaises(install.InstallRefused):
            install.download_verified("https://example.com/m.gguf", self.dir / "x.gguf", self.sha, None)

    def test_split_model_installs_every_part_and_refuses_unhashed(self):
        art = {"runtime": "llamacpp", "repo": "org/M-GGUF", "file": "Q4/M-Q4-00001-of-00002.gguf",
               "parts": [{"file": "Q4/M-Q4-00001-of-00002.gguf", "sha256": "a" * 64}, {"file": "Q4/M-Q4-00002-of-00002.gguf", "sha256": "b" * 64}]}
        infos = {"Q4/M-Q4-00001-of-00002.gguf": {"sha256": "a" * 64, "size": 10}, "Q4/M-Q4-00002-of-00002.gguf": {"sha256": "b" * 64, "size": 20}}
        got = []
        with mock.patch.object(install, "hf_model_info", return_value={"sha": "rev123", "cardData": {"license": "apache-2.0"}}), \
                mock.patch.object(install, "hf_file_info", side_effect=lambda repo, p, rev: infos[p]), \
                mock.patch.object(install, "install_dir", return_value=self.dir), \
                mock.patch.object(install, "disk_free", return_value=100 * GB), \
                mock.patch.object(install, "download_verified", side_effect=lambda url, dest, sha, size, bar: got.append((url, dest.name, sha)) or {"path": str(dest)}):
            r = install.install_hf_gguf(art, {"name": "M"}, yes=True)
        self.assertEqual(r["status"], "installed")
        self.assertEqual([g[1] for g in got], ["M-Q4-00001-of-00002.gguf", "M-Q4-00002-of-00002.gguf"])
        self.assertTrue(all("/resolve/rev123/" in g[0] for g in got), "downloads are pinned to one revision")
        infos["Q4/M-Q4-00002-of-00002.gguf"]["sha256"] = None
        with mock.patch.object(install, "hf_model_info", return_value={"sha": "rev123"}), \
                mock.patch.object(install, "hf_file_info", side_effect=lambda repo, p, rev: infos[p]):
            with self.assertRaises(install.InstallRefused):
                install.install_hf_gguf(art, {"name": "M"}, yes=True)

    def test_catalog_hash_must_agree_with_source(self):
        art = {"runtime": "llamacpp", "repo": "org/M-GGUF", "file": "m.gguf", "sha256": "c" * 64}
        with mock.patch.object(install, "hf_model_info", return_value={"sha": "r"}), \
                mock.patch.object(install, "hf_file_info", return_value={"sha256": "d" * 64, "size": 1}):
            with self.assertRaises(install.InstallRefused):
                install.install_hf_gguf(art, {}, yes=True)

    def test_declined_confirmation_downloads_nothing(self):
        art = {"runtime": "llamacpp", "repo": "org/M-GGUF", "file": "m.gguf"}
        with mock.patch.object(install, "hf_model_info", return_value={"sha": "r"}), \
                mock.patch.object(install, "hf_file_info", return_value={"sha256": "d" * 64, "size": 1}), \
                mock.patch.object(install, "install_dir", return_value=self.dir), \
                mock.patch.object(install, "disk_free", return_value=100 * GB), \
                mock.patch.object(install, "download_verified") as dl:
            r = install.install_hf_gguf(art, {}, yes=False, ask=lambda _: "n")
        self.assertEqual(r["status"], "cancelled")
        dl.assert_not_called()

    def test_not_enough_disk(self):
        art = {"runtime": "llamacpp", "repo": "org/M-GGUF", "file": "m.gguf"}
        with mock.patch.object(install, "hf_model_info", return_value={"sha": "r"}), \
                mock.patch.object(install, "hf_file_info", return_value={"sha256": "d" * 64, "size": 50 * GB}), \
                mock.patch.object(install, "install_dir", return_value=self.dir), \
                mock.patch.object(install, "disk_free", return_value=10 * GB):
            with self.assertRaises(install.InstallRefused):
                install.install_hf_gguf(art, {}, yes=True)


class _CatalogHandler(BaseHTTPRequestHandler):
    body = json.dumps({"schema": 1, "generated_at": "2026-12-01T00:00:00Z", "models": [{"id": "x", "tasks": ["chat"]}]}).encode()
    seen: list = []

    def do_GET(self):
        _CatalogHandler.seen.append(dict(self.headers))
        if self.headers.get("If-None-Match") == '"v1"':
            self.send_response(304)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("ETag", '"v1"')
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a):
        pass


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"HOMEPLATE_HOME": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_bundled_snapshot_when_offline(self):
        with mock.patch.dict(os.environ, {"HOMEPLATE_CATALOG_URL": "http://127.0.0.1:9/v1/catalog"}):
            r = catalog.update(timeout=2)
        self.assertEqual(r["status"], "offline")
        cat = catalog.load()
        self.assertEqual(cat["_origin"], "bundled snapshot")
        self.assertGreaterEqual(len(cat["models"]), 50)
        self.assertIn("Artificial Analysis", json.dumps(cat["sources"]))

    def test_update_etag_and_privacy(self):
        srv = HTTPServer(("127.0.0.1", 0), _CatalogHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/catalog"
        try:
            with mock.patch.dict(os.environ, {"HOMEPLATE_CATALOG_URL": url}):
                self.assertEqual(catalog.update()["status"], "updated")
                self.assertEqual(catalog.load()["models"][0]["id"], "x")
                self.assertEqual(catalog.update()["status"], "unchanged")
        finally:
            srv.shutdown()
            srv.server_close()
        sent = _CatalogHandler.seen[-1]
        self.assertEqual(sent.get("If-None-Match"), '"v1"')
        allowed = {"host", "user-agent", "accept", "accept-encoding", "connection", "if-none-match"}
        self.assertTrue({k.lower() for k in sent} <= allowed, f"unexpected headers: {set(sent)}")

    def test_match_by_alias_and_quant_suffix(self):
        cat = catalog._seed()
        e = catalog.match({"name": "Qwen3-4B-Instruct-2507-Q8_0.gguf"}, cat)
        self.assertEqual(e["id"], "qwen3-4b-instruct-2507")
        self.assertIsNone(catalog.match({"name": "totally-unknown-model.gguf"}, cat))


class LogicTests(unittest.TestCase):
    def test_per_task_quality_from_catalog(self):
        cat = {"models": [{"id": "m", "name": "M", "aliases": ["m-7b"], "quality": {"score": 80, "per_task": {"code": 70}},
                           "benchmarks": {"of": 100, "rank": {"code": 12}}}]}
        q, src, entry = quality_prior({"name": "m-7b.gguf"}, "code", cat)
        self.assertEqual(q, 70.0)
        self.assertIn("rank 12 of 100", src)
        q2, _, _ = quality_prior({"name": "m-7b.gguf"}, "chat", cat)
        self.assertEqual(q2, 80.0)

    def test_size_heuristic_without_catalog_match(self):
        q, src, entry = quality_prior({"name": "x", "gguf": {"params": 8e9, "quant": "Q4_K_M"}}, "chat", {"models": []})
        self.assertIsNone(entry)
        self.assertIn("heuristic", src)
        q3, _, _ = quality_prior({"name": "x", "gguf": {"params": 8e9, "quant": "Q3_K_M"}}, "chat", {"models": []})
        self.assertLess(q3, q)

    def test_downloads_respect_tier_and_skip_manual(self):
        cat = catalog._seed()
        small = suggest_downloads("chat", mcp_server.tier_hardware(8, 16), cat, set(), limit=50)
        big = suggest_downloads("chat", mcp_server.tier_hardware(24, 32), cat, set(), limit=50)
        self.assertTrue(all(d["artifact"]["runtime"] != "manual" for d in small + big))
        fits8 = [d for d in small if d["verdict"] == "fits"]
        self.assertTrue(all(d["artifact"]["size_bytes"] * 1.15 + 0.8 * GB <= 7 * GB for d in fits8))
        self.assertGreater(max(d["artifact"]["size_bytes"] for d in big if d["verdict"] == "fits"),
                           max(d["artifact"]["size_bytes"] for d in fits8))

    def test_every_task_resolves(self):
        for t in TASKS:
            self.assertEqual(resolve(t), t)
        self.assertEqual(resolve("stt"), "speech-to-text")
        with self.assertRaises(ValueError):
            resolve("juggling")


class MeasurementMathTests(unittest.TestCase):
    def test_solve_max_ctx_from_one_load(self):
        ctx = 8192
        kv_tok = 144 * 1024  # bytes per token of KV cache
        facts = {"buffers": {"kv_gpu": kv_tok * ctx, "model_gpu": 4 * GB, "compute_gpu": 300 * 1024 ** 2}}
        g = {"n_embd": 2560, "context_length": 262144}
        n = solve_max_ctx(facts, ctx, 16 * GB, "cuda", g)
        self.assertEqual(n % 1024, 0)
        self.assertGreater(n, ctx)
        more = solve_max_ctx(facts, ctx, 20 * GB, "cuda", g)
        self.assertGreater(more, n)
        self.assertIsNone(solve_max_ctx({"buffers": {}}, ctx, 16 * GB, "cuda", g))
        capped = solve_max_ctx(facts, ctx, 200 * GB, "cuda", {"n_embd": 2560, "context_length": 32768})
        self.assertEqual(capped, 32768)

    def test_extrapolate_image_power_law(self):
        runs = [{"width": 256, "height": 256, "step_seconds": 0.1, "decode_seconds": 0.2, "load_seconds": 5, "compute_mb": {"dit": 100, "vae": 200}, "params_vram_mb": 6000},
                {"width": 512, "height": 512, "step_seconds": 0.4, "decode_seconds": 0.8, "load_seconds": 5, "compute_mb": {"dit": 400, "vae": 800}, "params_vram_mb": 6000}]
        est = extrapolate_image(runs, {"width": 1024, "height": 1024, "steps": 8}, 16)
        self.assertAlmostEqual(est["alpha"], 1.0, places=2)
        self.assertAlmostEqual(est["est_seconds_per_step"], 1.6, places=2)
        self.assertGreater(est["est_peak_vram_gb"], 6000 / 1024)

    def test_word_error_rate(self):
        self.assertEqual(wer("a b c d", "a b c d"), 0)
        self.assertAlmostEqual(wer("a b c d", "a x c d"), 0.25)

    def test_speech_score_prefers_real_time(self):
        slow_best = stt_score(88, 0.0, 0.3)
        fast_good = stt_score(86, 0.019, 6.0)
        self.assertGreater(fast_good, slow_best)
        self.assertGreater(stt_score(86, 0.0, 6.0), stt_score(86, 0.2, 6.0))

    def test_speech_pick_agreement_handles_zero_error(self):
        rows = [{"model": "a", "quality": 88, "fast_wer": 0.0, "full_wer": 0.0, "fast_x_realtime": 4.0, "full_x_realtime": 6.0},
                {"model": "b", "quality": 50, "fast_wer": 0.0, "full_wer": 0.02, "fast_x_realtime": 9.0, "full_x_realtime": 12.0}]
        self.assertEqual(stt_pick_agreement(rows), {"pick": True, "fast_pick": "a", "full_pick": "a", "same": True})


class CliTests(unittest.TestCase):
    def test_tasks_and_catalog_search_json(self):
        import subprocess
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent / "src"))
        with tempfile.TemporaryDirectory() as t:
            env["HOMEPLATE_HOME"] = t
            out = subprocess.run([sys.executable, "-m", "homeplate", "tasks", "--json"], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("speech-to-text", json.loads(out.stdout))
            out = subprocess.run([sys.executable, "-m", "homeplate", "catalog", "search", "whisper", "--json"], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(any("whisper" in e["id"] for e in json.loads(out.stdout)))


class PickRobustnessTests(unittest.TestCase):
    def test_quality_check_retries_and_separates_no_answer_from_wrong(self):
        from homeplate.evaluate import quality_check
        self.assertEqual(quality_check(lambda q: "391", "chat")[0], True)
        answers = iter(["392", "Tokyo"])
        ok, got, note = quality_check(lambda q: next(answers), "chat")
        self.assertTrue(ok)
        self.assertEqual(got, ["392", "Tokyo"])
        self.assertIn("second", note)
        answers = iter(["392", "Kyoto"])
        self.assertIs(quality_check(lambda q: next(answers), "chat")[0], False)
        ok, _, note = quality_check(lambda q: "", "chat")
        self.assertIsNone(ok)  # thinking ran out of budget: inconclusive, not a failure
        self.assertIn("not checked", note)

    def test_pick_keeps_checking_past_a_failed_candidate(self):
        from homeplate import pick as pick_mod
        models = [{"id": f"m{i}", "runtime": "llamacpp", "name": f"m{i}", "kind": "text"} for i in range(4)]
        scores = {"m0": 90, "m1": 80, "m2": 70, "m3": 60}
        checked = []

        def fake_plan(m, task, hw, cat, headroom):
            return {"model": m["id"], "name": m["name"], "verdict": "fits", "score": scores[m["id"]],
                    "reasons": [], "measured": {}, "estimated": {}}

        def fake_eval(m, p, hw, budget_s=0):
            checked.append(m["id"])
            p["verdict"] = "failed_probe" if m["id"] in ("m0", "m1") else "verified"

        scan_result = {"hardware": {"os": {"system": "Linux", "release": ""}, "cpu": {"name": "x"},
                                    "ram": {"total_bytes": 32 * GB}, "gpus": []}, "runtimes": {}, "models": models}
        with mock.patch.object(pick_mod, "plan_model", fake_plan), mock.patch.object(pick_mod, "evaluate", fake_eval), \
                mock.patch.object(pick_mod.catalog_mod, "load_auto", return_value={"models": []}), \
                mock.patch.object(pick_mod, "all_models", return_value=models, create=True), \
                mock.patch.object(pick_mod, "launch_hint", return_value=None):
            r = pick_mod.pick("chat", top_n=2, scan_result=scan_result, downloads=False)
        self.assertEqual(checked, ["m0", "m1", "m2", "m3"])  # two failures did not stop the search
        self.assertEqual(r["winner"]["model"], "m2")
        self.assertEqual(r["checked"], 4)


class CatalogNameTests(unittest.TestCase):
    def test_quant_suffixes_with_underscores_are_stripped(self):
        from homeplate.catalog import norm
        self.assertEqual(norm("z_image_turbo-Q8_0.gguf"), "z-image-turbo")
        self.assertEqual(norm("gemma-4-12b-it-Q4_K_M.gguf"), "gemma-4-12b-it")
        self.assertEqual(norm("Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf"), "qwen3-6-35b-a3b")
        self.assertEqual(norm("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "qwen4-35b-a3b")
        self.assertEqual(norm("qwen3-coder-30b-a3b-instruct"), "qwen3-coder-30b-a3b-instruct")

    def test_installed_image_model_is_not_suggested_again(self):
        from homeplate import catalog
        from homeplate.logic import plan_model
        cat = {"models": [{"id": "z-image-turbo", "name": "Z-Image Turbo", "aliases": ["z-image-turbo"], "tasks": ["text-to-image"],
                           "artifacts": []}]}
        m = {"id": "sdcpp:z_image_turbo-Q8_0.gguf", "runtime": "sdcpp", "name": "z_image_turbo-Q8_0.gguf", "kind": "diffusion",
             "task": "text-to-image", "status": "ok", "size_bytes": 7 * GB}
        hw = {"os": {"system": "Linux", "release": ""}, "cpu": {"name": "x"}, "ram": {"total_bytes": 32 * GB},
              "gpus": [{"name": "X", "backend": "cuda", "vram_total_bytes": 24 * GB, "vram_free_bytes": 22 * GB}]}
        self.assertEqual(catalog.match(m, cat)["id"], "z-image-turbo")
        self.assertEqual(plan_model(m, "text-to-image", hw, cat)["quality"]["catalog_id"], "z-image-turbo")


class LaunchSafetyTests(unittest.TestCase):
    """Nothing Home Plate starts goes through a shell, and Windows batch files are refused."""

    def test_check_argv_refuses_batch_files_on_windows(self):
        from homeplate import util
        with mock.patch.object(util, "is_windows", return_value=True):
            for exe in ("C:/x/llama-server.cmd", "C:/x/tool.BAT", '"C:/x/run.bat"'):
                with self.assertRaises(ValueError):
                    util.check_argv([exe, "-m", "model&calc.gguf"])
            self.assertEqual(util.check_argv(["C:/x/llama-server.exe", "-m", "a&b.gguf"])[0], "C:/x/llama-server.exe")
            code, _, err = util.run(["C:/x/llama-server.cmd", "--version"])
            self.assertEqual(code, -1)
            self.assertIn("refusing", err)
            with mock.patch.object(util.shutil, "which", return_value="C:/bin/llama-server.CMD"):
                self.assertIsNone(util.which(["llama-server"]))
        with mock.patch.object(util, "is_windows", return_value=False):
            self.assertEqual(util.check_argv(["/usr/bin/run.cmd"])[0], "/usr/bin/run.cmd")
        with self.assertRaises(ValueError):
            util.check_argv([])

    def test_no_shell_anywhere_in_the_python_package(self):
        src = Path(__file__).resolve().parents[1] / "src" / "homeplate"
        for f in src.rglob("*.py"):
            text = f.read_text(encoding="utf-8")
            self.assertNotIn("shell=True", text, f.name)
            self.assertNotIn("os.system(", text, f.name)
            self.assertNotIn("os.popen(", text, f.name)

    def test_ensure_model_refuses_a_batch_server_and_bad_arguments(self):
        import homeplate
        from homeplate import util
        win = {"model": "m", "verdict": "verified", "launch": {"base_url": "http://127.0.0.1:1/v1", "model": "m",
                                                              "command": ["C:/x/server.bat", "--port", "0"]}}
        with mock.patch("homeplate.pick.pick", return_value={"winner": win}), \
                mock.patch.object(util, "is_windows", return_value=True), \
                mock.patch.object(homeplate.subprocess, "Popen") as popen:
            ep = homeplate.ensure_model("chat", start=True)
        self.assertFalse(ep.ok)
        self.assertIn("refusing", ep.reason)
        popen.assert_not_called()
        for kwargs in ({"port": "80&calc"}, {"port": 70000}, {"budget_s": float("inf")}, {"budget_s": True}):
            with self.assertRaises(ValueError):
                homeplate.ensure_model("chat", **kwargs)
        with self.assertRaises(ValueError):
            homeplate.ensure_model(["chat"])

    def test_mcp_tool_numbers_are_checked_before_anything_runs(self):
        from homeplate import mcp_server
        with mock.patch("homeplate.pick.pick") as pick:
            for args in ({"task": "chat", "top": "2&calc"}, {"task": "chat", "top": 0}, {"task": "chat", "top": 2.5},
                         {"task": "chat", "budget_s": float("inf")}, {"task": "chat", "budget_s": "nan"},
                         {"task": "chat", "budget_s": True}, {"task": ["chat"]}, {"task": "x" * 500}):
                with self.assertRaises(ValueError, msg=str(args)):
                    mcp_server.call_tool("pick", args)
            pick.assert_not_called()
            reply = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                       "params": {"name": "pick", "arguments": {"task": "chat", "top": "2&calc"}}})
            self.assertTrue(reply["result"]["isError"])
            pick.assert_not_called()
        with self.assertRaises(ValueError):
            mcp_server.call_tool("best_for_task", {"task": "chat", "vram_gb": "1e400"})


class SelfUpdateTests(unittest.TestCase):
    """With no source configured, self-update installs only a wheel that matches SHA256SUMS."""

    def release(self, wheel_bytes=b"wheel", listed=None, version="9.9.9"):
        d = Path(tempfile.mkdtemp())
        name = "homeplate-9.9.9-py3-none-any.whl"
        (d / name).write_bytes(wheel_bytes)
        h = listed or hashlib.sha256(wheel_bytes).hexdigest()
        (d / "SHA256SUMS").write_text(f"{h}  {name}\n", encoding="utf-8")
        (d / "version.json").write_text(json.dumps({"version": version, "wheel": name}), encoding="utf-8")
        return d, name

    def run_update(self, folder, kind="pip", dry_run=False):
        from homeplate import selfupdate
        env = {"HOMEPLATE_RELEASES_URL": folder.as_uri(), "HOMEPLATE_SOURCE": ""}
        seen = {}

        def fake_call(cmd):
            seen["cmd"] = cmd
            seen["existed"] = os.path.isfile(cmd[-1])
            seen["bytes"] = Path(cmd[-1]).read_bytes() if seen["existed"] else None
            return 0
        with mock.patch.dict(os.environ, env), mock.patch.object(selfupdate, "install_kind", return_value=kind), \
                mock.patch.object(selfupdate.subprocess, "call", side_effect=fake_call):
            res = selfupdate.self_update(dry_run=dry_run)
        return res, seen

    def test_installs_the_checked_wheel_and_cleans_up(self):
        folder, name = self.release()
        res, seen = self.run_update(folder)
        self.assertTrue(res["ok"], res)
        self.assertTrue(seen["existed"])
        self.assertEqual(seen["bytes"], b"wheel")
        self.assertTrue(seen["cmd"][-1].endswith(name))
        self.assertIn("install", seen["cmd"])
        self.assertFalse(os.path.exists(seen["cmd"][-1]), "the downloaded wheel is removed afterwards")

    def test_tampered_wheel_is_refused_and_nothing_runs(self):
        folder, _ = self.release(listed="0" * 64)
        res, seen = self.run_update(folder)
        self.assertFalse(res["ok"])
        self.assertIn("does not match", res["message"])
        self.assertNotIn("cmd", seen)

    def test_up_to_date_and_bad_release_lists(self):
        folder, _ = self.release(version="0.0.1")
        res, seen = self.run_update(folder)
        self.assertTrue(res["ok"])
        self.assertIn("already up to date", res["message"])
        self.assertNotIn("cmd", seen)
        (folder / "version.json").write_text('{"version": "9.9.9", "wheel": "../evil.whl"}', encoding="utf-8")
        res, seen = self.run_update(folder)
        self.assertFalse(res["ok"])
        self.assertNotIn("cmd", seen)
        (folder / "version.json").write_text("<html>not found</html>", encoding="utf-8")
        res, seen = self.run_update(folder)
        self.assertFalse(res["ok"])
        self.assertNotIn("cmd", seen)

    def test_dry_run_downloads_nothing(self):
        folder, _ = self.release()
        res, seen = self.run_update(folder, dry_run=True)
        self.assertTrue(res["ok"])
        self.assertIn("would update", res["message"])
        self.assertNotIn("cmd", seen)


class OllamaApiOnlyTests(unittest.TestCase):
    """Models Ollama lists but whose files are not readable (a Linux service install, say) still show up."""

    SHOW = {"capabilities": ["completion", "tools", "thinking"],
            "details": {"parameter_size": "2.0B", "quantization_level": "Q4_K_M"},
            "model_info": {"general.architecture": "qwen3", "general.file_type": 15, "general.parameter_count": 2031739904,
                           "qwen3.block_count": 28, "qwen3.context_length": 40960, "qwen3.embedding_length": 2048,
                           "qwen3.attention.head_count": 16, "qwen3.attention.head_count_kv": 8,
                           "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128}}

    def fake_json(self, url, body=None, timeout=None):
        if url.endswith("/api/version"):
            return {"version": "0.40.21"}
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3:1.7b", "size": 1359293444, "digest": "8f68"}]}
        if url.endswith("/api/show"):
            return self.SHOW
        return {"models": []}

    def test_api_only_model_is_listed_and_planned(self):
        from homeplate.logic import plan_text
        from homeplate.runtimes import text
        empty = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {"OLLAMA_MODELS": empty}), mock.patch.object(text, "http_ok", return_value=True), \
                mock.patch.object(text, "http_json", side_effect=self.fake_json):
            res = text.detect_ollama()
        self.assertEqual(len(res["models"]), 1)
        m = res["models"][0]
        self.assertTrue(m["api_only"])
        self.assertEqual(m["kind"], "text")
        self.assertTrue(m["caps_declared"]["tools"])
        self.assertEqual(m["gguf"]["n_layer"], 28)
        self.assertEqual(m["gguf"]["kv_bytes_per_token"], 28 * 8 * 256 * 2)
        self.assertEqual(m["gguf"]["quant"], "Q4_K_M")
        self.assertTrue(any("not readable" in n for n in res["notes"]))
        plan = plan_text(m, "chat", mcp_server.tier_hardware(8, 16), catalog._seed())
        self.assertEqual(plan["verdict"], "fits")
        # No file, so llama.cpp cannot offer it; only Ollama can run it.
        self.assertEqual(text.detect_llamacpp([], res["models"])["models"], [])

    def test_store_models_are_not_listed_twice(self):
        from homeplate.runtimes import text
        store = {"id": "ollama:qwen3:1.7b", "runtime": "ollama", "name": "qwen3:1.7b", "kind": "text", "problems": [],
                 "caps_declared": {}, "status": "ok"}
        with mock.patch.object(text, "ollama_store_models", return_value=[store]), \
                mock.patch.object(text, "http_ok", return_value=True), mock.patch.object(text, "http_json", side_effect=self.fake_json):
            res = text.detect_ollama()
        self.assertEqual([m["name"] for m in res["models"]], ["qwen3:1.7b"])
        self.assertFalse(res["models"][0].get("api_only"))
        self.assertEqual(res["notes"], [])


if __name__ == "__main__":
    unittest.main()
