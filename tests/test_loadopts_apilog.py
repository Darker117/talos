"""Load settings (LM Studio style) and the API connection / request log:  python -m unittest discover -s tests"""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TALOS_HOME", tempfile.mkdtemp(prefix="talos-test-"))
os.environ["TALOS_DEV"] = "1"

from talos import apilog, loadopts, planner  # noqa: E402
from talos.hardware import GB  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import fake_moe, machine  # noqa: E402

ALL_CAPS = {"-ot", "-np", "--jinja", "-fa", "--flash-attn", "-ctk", "-ctv", "-nkvo", "--no-kv-offload", "-tb",
            "--threads-batch", "-ub", "--ubatch-size", "-b", "--rope-freq-base", "--rope-freq-scale", "--rope-scaling",
            "--override-kv", "-s", "--seed", "-kvu", "--kv-unified", "-no-kvu", "-sm", "--split-mode", "-mg",
            "--main-gpu", "--swa-full", "-rea", "--reasoning", "--load-mode", "-lm", "--mlock", "--no-mmap"}
NEW_HELP = "-fa,   --flash-attn [on|off|auto]   set Flash Attention use\n-lm,   --load-mode MODE"


def exps_on_cpu(args: list[str], n_layer: int) -> set[int]:
    ot = args[args.index("-ot") + 1] if "-ot" in args else ""
    rules = [r.rsplit("=", 1)[0] for r in ot.split(",") if r.endswith("=CPU")]
    return {i for i in range(n_layer) if any(re.search(r, f"blk.{i}.ffn_up_exps.weight") for r in rules)}


class LoadSettingsTests(unittest.TestCase):
    def tearDown(self):
        loadopts.save("test-model", {})

    def test_clean_drops_auto_and_casts(self):
        got = loadopts.clean({"ctx": "8192", "kv_type": "auto", "kv_offload": "off", "gpu_layers": "",
                              "flash_attn": "ON", "rope_freq_base": "1000000", "not_a_setting": 5})
        self.assertEqual(got, {"ctx": 8192, "kv_offload": False, "flash_attn": "on", "rope_freq_base": 1e6})

    def test_clean_rejects_bad_values(self):
        for bad in ({"ctx": "lots"}, {"kv_type": "q9_9"}, {"users": 0}, {"users": 500}, {"ctx": 100}):
            with self.assertRaises(ValueError, msg=bad):
                loadopts.clean(bad)

    def test_saved_settings_merge_under_this_load(self):
        loadopts.save("test-model", {"ctx": 8192, "gpu_layers": 4, "kv_type": "q8_0"})
        m = loadopts.merged("test-model", {"ctx": 4096, "gpu_max_buffer": 5})
        self.assertEqual(m["ctx"], 4096)              # this load wins
        self.assertEqual(m["gpu_layers"], 4)          # the saved one fills in
        self.assertEqual(m["gpu_max_buffer"], 5)      # a self-repair key passes through
        self.assertNotIn("gpu_layers", loadopts.merged("", {}))   # the form sends the whole set itself
        loadopts.save("test-model", {})
        self.assertEqual(loadopts.saved("test-model"), {})

    def test_manual_gpu_layers_are_the_last_layers(self):
        mi = fake_moe(n_layer=8, expert_gb=0.5)
        p = planner.plan(mi, machine(vram_gb=24, ram_gb=32), planner.PlanOptions(ctx=4096, gpu_layers=3))
        args = planner.build_args(p, "m.gguf", ALL_CAPS, 9000, NEW_HELP)
        self.assertEqual(args[args.index("-ngl") + 1], "3")
        self.assertTrue(p.manual)
        self.assertEqual(exps_on_cpu(args, 8), {0, 1, 2, 3, 4})
        self.assertEqual(p.strategy, "static")       # auto MoE cache stays off with a hand-made layout
        self.assertTrue(any("3 of 8 layers" in w for w in p.warnings))

    def test_cpu_moe_layers_like_n_cpu_moe(self):
        mi = fake_moe(n_layer=8, expert_gb=0.5)
        p = planner.plan(mi, machine(vram_gb=24, ram_gb=32), planner.PlanOptions(ctx=4096, cpu_moe_layers=5))
        args = planner.build_args(p, "m.gguf", ALL_CAPS, 9000, NEW_HELP)
        self.assertEqual(args[args.index("-ngl") + 1], "999")
        self.assertEqual(exps_on_cpu(args, 8), {0, 1, 2, 3, 4})

    def test_too_many_gpu_layers_warns(self):
        mi = fake_moe(n_layer=8, expert_gb=1.5)
        p = planner.plan(mi, machine(vram_gb=4, ram_gb=32), planner.PlanOptions(ctx=4096, gpu_layers=8, cpu_moe_layers=0))
        self.assertTrue(any("may run out of memory" in w for w in p.warnings), p.warnings)

    def test_every_option_becomes_a_flag(self):
        o = planner.PlanOptions(ctx=4096, kv_type="q8_0", kv_type_v="q4_0", kv_offload=False, flash_attn="on",
                                batch=4096, ubatch=1024, threads_batch=6, rope_freq_base=1e6, rope_freq_scale=0.5,
                                rope_scaling="yarn", experts_used=2, seed=7, kv_unified="on", mmap="off", mlock="on",
                                swa_full=True, reasoning="off", split_mode="row", main_gpu=1)
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24, ram_gb=32), o)
        a = planner.build_args(p, "m.gguf", ALL_CAPS, 9000, NEW_HELP)
        s = " ".join(a)
        for want in ("-ctk q8_0 -ctv q4_0", "-fa on", "-nkvo", "-tb 6", "-ub 1024 -b 4096", "--rope-freq-base 1000000",
                     "--rope-freq-scale 0.5", "--rope-scaling yarn", "--override-kv testmoe.expert_used_count=int:2",
                     "-s 7", "-kvu", "--swa-full", "--reasoning off", "-sm row", "-mg 1", "--load-mode mlock"):
            self.assertIn(want, s)

    def test_flags_the_engine_lacks_are_left_out(self):
        o = planner.PlanOptions(ctx=4096, kv_offload=False, rope_freq_base=1e6, seed=7, reasoning="off")
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24, ram_gb=32), o)
        a = planner.build_args(p, "m.gguf", {"-ot", "-np"}, 9000, "")
        for flag in ("-nkvo", "--rope-freq-base", "-s", "--reasoning"):
            self.assertNotIn(flag, a)

    def test_quantised_v_cache_without_flash_attention_warns(self):
        o = planner.PlanOptions(ctx=4096, kv_type_v="q4_0", flash_attn="off")
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24), o)
        self.assertTrue(any("flash attention" in w for w in p.warnings))

    def test_mmap_off_for_a_model_bigger_than_ram_warns(self):
        o = planner.PlanOptions(mmap="off")
        p = planner.plan(fake_moe(n_layer=16, expert_gb=4), machine(vram_gb=8, ram_gb=16), o)
        self.assertTrue(any("mmap is off" in w for w in p.warnings))


class ApiLogTests(unittest.TestCase):
    def setUp(self):
        apilog.clear()
        self.connects = []
        self._prev = apilog.on_connect
        apilog.on_connect = lambda text, c: self.connects.append(text)

    def tearDown(self):
        apilog.on_connect = self._prev

    @staticmethod
    def fake(path="/v1/models", method="GET", ip="127.0.0.1", **headers):
        return SimpleNamespace(headers=headers, client_address=(ip, 5000), path=path, command=method)

    def test_app_names(self):
        cases = [({"User-Agent": "OpenAI/Python 1.40.0"}, "OpenAI Python SDK"), ({"User-Agent": "curl/8.4.0"}, "curl"),
                 ({"X-Title": "Cline", "User-Agent": "node"}, "Cline"),
                 ({"User-Agent": "Mozilla/5.0 (Windows NT 10.0)", "Origin": "https://chat.example.com"}, "web page on chat.example.com"),
                 ({"User-Agent": "python-httpx/0.27"}, "Python (httpx)"), ({}, "unknown app")]
        for headers, want in cases:
            self.assertEqual(apilog.app_name(headers), want)

    def test_engine_errors_lose_anything_quoted(self):
        e = apilog.safe_error("[json.exception.parse_error.101] parse error at line 1, column 5: syntax error "
                              "while parsing value - invalid literal; last read: '{\"messages\": my secret plan'")
        self.assertNotIn("secret", e)
        self.assertNotIn("messages", e)
        self.assertIn("parse error", e)

    def test_window_and_terminal_are_not_outside_apps(self):
        self.assertIsNone(apilog.begin(self.fake(**{"X-Talos-Client": "window"}), "Talos :8420"))
        self.assertIsNone(apilog.begin(self.fake(**{"X-Talos-Client": "cli"}), "Talos :8420"))
        self.assertEqual(self.connects, [])

    def test_polling_collapses_into_one_line(self):
        for _ in range(3):
            e = apilog.begin(self.fake(**{"User-Agent": "curl/8"}), "local server :1234")
            e["status"] = 200
            apilog.end(e, time.time())
        reqs = apilog.requests()
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["count"], 3)
        self.assertEqual(len(self.connects), 1)

    def test_an_app_back_after_a_quiet_spell_is_announced_again(self):
        e = apilog.begin(self.fake(**{"User-Agent": "curl/8"}), "local server :1234")
        apilog.end(e, time.time())
        for c in apilog.CLIENTS.values():
            c["last"] -= apilog.NEW_AFTER_S + 5
        apilog.end(apilog.begin(self.fake(**{"User-Agent": "curl/8"}), "local server :1234"), time.time())
        self.assertEqual(len(self.connects), 2)
        self.assertIn("curl connected from this PC", self.connects[0])


class EngineLogPrivacyTests(unittest.TestCase):
    def test_prompts_never_reach_the_engine_log(self):
        from talos.runtime import LogPrivacy
        p = LogPrivacy()
        lines = ["0.01.000.000 I slot launch_slot_: id  0 | task 0 | processing task",
                 '0.01.000.001 D srv  log_server_r: request:  {"messages":[{"role":"user","content":"MY SECRET"}]}',
                 '0.01.000.002 D srv  log_server_r: response: {"choices":[{"message":{"content":"SECRET ANSWER"}}]}',
                 "0.01.000.003 D slot update_slots: formatted_chat: <|im_start|>user", "MY SECRET, line two", "<|im_end|>",
                 "0.01.000.004 D slot update_slots: prompt token   3:   1234 'SECRET'",
                 "0.01.000.005 I slot print_timing: id  0 | task 0 | prompt eval time = 282 ms",
                 "INFO 12-16 10:00:00 Received request chatcmpl-1: prompt: '<|im_start|>SECRET', params: x"]
        kept = [x for x in (p.filter(line) for line in lines) if x is not None]
        self.assertFalse([k for k in kept if "SECRET" in k], kept)
        self.assertIn("0.01.000.005 I slot print_timing: id  0 | task 0 | prompt eval time = 282 ms", kept)
        self.assertEqual(sum("left out of Talos's log" in k for k in kept), 5)


class _Upstream(BaseHTTPRequestHandler):
    """A pretend llama-server: answers chat requests, streamed or not."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        usage = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for d in ({"choices": [{"delta": {"content": "SECRET-"}}]}, {"choices": [{"delta": {"content": "ANSWER"}}]},
                      {"choices": [{"delta": {}, "finish_reason": "length"}]},
                      {"choices": [], "usage": usage, "timings": {"predicted_per_second": 42.0, "predicted_n": 3}}):
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({"choices": [{"message": {"content": "SECRET-ANSWER"}, "finish_reason": "stop"}],
                           "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ApiLogEndToEndTests(unittest.TestCase):
    """A real request through Talos's /v1 proxy: logged, announced, and without its prompt or answer."""

    @classmethod
    def setUpClass(cls):
        from talos import server
        from talos.runtime import ENGINE
        cls.ENGINE = ENGINE
        cls.up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        threading.Thread(target=cls.up.serve_forever, daemon=True).start()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.srv = server.Server(("127.0.0.1", cls.port), server.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.saved = (ENGINE.state, ENGINE.upstream, ENGINE.kind, ENGINE.backend_key)
        ENGINE.state, ENGINE.upstream, ENGINE.kind, ENGINE.backend_key = "ready", cls.up.server_address[:2], "llamacpp", None

    @classmethod
    def tearDownClass(cls):
        cls.ENGINE.state, cls.ENGINE.upstream, cls.ENGINE.kind, cls.ENGINE.backend_key = cls.saved
        cls.srv.shutdown()
        cls.up.shutdown()

    def setUp(self):
        apilog.clear()
        self._prev = apilog.on_connect
        apilog.on_connect = lambda text, c: self.ENGINE.event("connect", text)

    def tearDown(self):
        apilog.on_connect = self._prev

    def chat(self, stream: bool, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        body = json.dumps({"model": "test-model", "stream": stream,
                           "messages": [{"role": "user", "content": "TOP-SECRET-PROMPT"}]})
        c.request("POST", "/v1/chat/completions?secret=QUERY-SECRET", body=body,
                  headers={"Content-Type": "application/json", **headers})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, out

    def assert_no_secrets(self):
        dumped = json.dumps(apilog.requests()) + json.dumps(apilog.clients())
        log_file = Path(apilog.log_file())
        dumped += log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        for secret in ("TOP-SECRET-PROMPT", "SECRET-ANSWER", "QUERY-SECRET"):
            self.assertNotIn(secret, dumped)

    def test_plain_request(self):
        status, out = self.chat(False, **{"User-Agent": "OpenAI/Python 1.40.0"})
        self.assertEqual(status, 200)
        self.assertIn(b"SECRET-ANSWER", out)           # the app gets its answer...
        r = apilog.requests()[0]
        self.assertEqual((r["app"], r["model"], r["status"], r["prompt_tokens"], r["tokens"], r["finish"]),
                         ("OpenAI Python SDK", "test-model", 200, 11, 3, "stop"))
        self.assertEqual(r["path"], "/v1/chat/completions")
        self.assertTrue(any(e["kind"] == "connect" and "OpenAI Python SDK" in e["text"] for e in self.ENGINE.events))
        self.assert_no_secrets()                       # ...the log never sees it

    def test_streamed_request(self):
        status, out = self.chat(True, **{"User-Agent": "curl/8.4.0"})
        self.assertEqual(status, 200)
        r = apilog.requests()[0]
        self.assertTrue(r["stream"])
        self.assertEqual((r["prompt_tokens"], r["tokens"], r["tok_s"], r["finish"]), (11, 3, 42.0, "length"))
        self.assertIsNotNone(r["ttft_ms"])
        self.assertLessEqual(r["ttft_ms"], r["ms"])
        self.assert_no_secrets()

    def test_own_window_is_not_logged(self):
        status, _ = self.chat(False, **{"X-Talos-Client": "window"})
        self.assertEqual(status, 200)
        self.assertEqual(apilog.requests(), [])


if __name__ == "__main__":
    unittest.main()
