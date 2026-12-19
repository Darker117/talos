"""Core checks that need no network, GPU or llama.cpp:  python -m unittest discover -s tests"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TALOS_HOME", tempfile.mkdtemp(prefix="talos-test-"))
os.environ["TALOS_DEV"] = "1"

from talos import hub, planner  # noqa: E402
from talos.gguf import GGUFFile, ModelInfo, Tensor  # noqa: E402
from talos.hardware import GB, GPU, Hardware  # noqa: E402

MB = 1 << 20


def fake_moe(n_layer=8, expert_gb=1.0, core_mb=200, experts=64, used=4) -> ModelInfo:
    """A synthetic MoE GGUF: per layer a dense core plus three routed-expert tensors."""
    ts, off = [], 0

    def add(name, nbytes):
        nonlocal off
        ts.append(Tensor(name, (1,), 12, off, int(nbytes), 0))
        off += int(nbytes)

    add("token_embd.weight", 300 * MB)
    for i in range(n_layer):
        add(f"blk.{i}.attn_q.weight", core_mb * MB)
        add(f"blk.{i}.ffn_norm.weight", 1 * MB)
        for part in ("gate", "up", "down"):
            add(f"blk.{i}.ffn_{part}_exps.weight", expert_gb * GB / 3)
    add("output.weight", 300 * MB)
    kv = {"general.architecture": "testmoe", "testmoe.block_count": n_layer,
          "testmoe.expert_count": experts, "testmoe.expert_used_count": used,
          "testmoe.context_length": 32768, "testmoe.embedding_length": 2048,
          "testmoe.attention.head_count": 16, "testmoe.attention.head_count_kv": 4,
          "testmoe.attention.key_length": 128, "testmoe.attention.value_length": 128}
    return ModelInfo(files=[GGUFFile("fake.gguf", off, 3, kv, ts, 0)])


def machine(vram_gb=8, ram_gb=16) -> Hardware:
    return Hardware(cpu="test", cores=8, threads=16, ram_total=int(ram_gb * GB), ram_available=int(ram_gb * GB),
                    gpus=[GPU("Test GPU", "nvidia", int(vram_gb * GB), int(vram_gb * GB), int(vram_gb * GB),
                              bandwidth_gbs=400)] if vram_gb else [],
                    disk_free=500 * GB, ssd_gbs=3.5, ram_gbs=60)


class PlannerTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(planner.classify("blk.12.ffn_up_exps.weight")[:2], ("expert", 12))
        self.assertEqual(planner.classify("per_layer_token_embd.weight")[0], "sparse")
        self.assertNotEqual(planner.classify("blk.3.attn_q.weight")[0], "expert")

    def test_everything_fits_on_gpu(self):
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24), planner.PlanOptions(ctx=4096))
        self.assertEqual(p.mode, "gpu")
        self.assertEqual(p.overrides, [])
        # only token_embd stays in RAM (llama.cpp always keeps the embedding lookup on the CPU)
        self.assertLessEqual(p.tiers.get("ram", 0), 300 * MB)
        self.assertEqual(p.tiers.get("ssd", 0), 0)

    def test_hybrid_keeps_core_on_gpu_and_offloads_experts(self):
        mi = fake_moe(n_layer=8, expert_gb=1.5)          # ~14 GB of experts, 8 GB GPU
        p = planner.plan(mi, machine(vram_gb=8, ram_gb=32), planner.PlanOptions(ctx=4096))
        self.assertIn(p.mode, ("hybrid", "stream"))
        self.assertGreaterEqual(p.ngl, mi.n_layer)       # all layers "on GPU"; experts redirected
        self.assertTrue(p.overrides, "expected -ot overrides for routed experts")
        rx = re.compile(p.overrides[0].rsplit("=", 1)[0])
        offloaded = {i for i in range(8) if rx.search(f"blk.{i}.ffn_down_exps.weight")}
        self.assertTrue(offloaded)
        self.assertFalse(rx.search("blk.0.attn_q.weight"), "dense core must never be offloaded")
        self.assertLessEqual(p.tiers["vram"], 8 * GB)

    def test_bigger_than_ram_streams_from_ssd(self):
        p = planner.plan(fake_moe(n_layer=16, expert_gb=4), machine(vram_gb=8, ram_gb=16), planner.PlanOptions())
        self.assertEqual(p.mode, "stream")
        self.assertGreater(p.tiers["ssd"], 0)
        self.assertTrue(p.no_repack)

    def test_multi_user_scales_context(self):
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24),
                         planner.PlanOptions(ctx=4096, users=4))
        args = planner.build_args(p, "m.gguf", {"-ot", "-np", "--jinja", "-fa"}, 9000)
        self.assertEqual(args[args.index("-c") + 1], str(4096 * 4))
        self.assertEqual(args[args.index("-np") + 1], "4")

    def test_quick_fit_labels(self):
        hw = machine(vram_gb=8, ram_gb=16)
        self.assertEqual(planner.quick_fit(4 * GB, hw)["verdict"], "vram")
        self.assertEqual(planner.quick_fit(15 * GB, hw)["verdict"], "ram")
        self.assertEqual(planner.quick_fit(300 * GB, hw)["verdict"], "stream")
        hw.disk_free = 10 * GB
        self.assertEqual(planner.quick_fit(300 * GB, hw)["verdict"], "nodisk")


class HubTests(unittest.TestCase):
    def test_quant_labels(self):
        self.assertEqual(hub.quant_label("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"), "UD-IQ1_S")
        self.assertEqual(hub.quant_label("model-Q4_K_M.gguf"), "Q4_K_M")

    def test_aux_files(self):
        self.assertTrue(hub.is_aux_file("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"))
        self.assertTrue(hub.is_aux_file("mmproj-F16.gguf"))
        self.assertFalse(hub.is_aux_file("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"))

    def test_group_split_variants(self):
        files = [{"path": f"UD-IQ1_S/M-UD-IQ1_S-0000{i}-of-00003.gguf", "size": 10} for i in (1, 2, 3)]
        files += [{"path": "M-Q4_K_M.gguf", "size": 7}, {"path": "dspark-M-Q8_0.gguf", "size": 3}]
        g = hub.group_variants(files)
        variants = {v["label"]: v for v in g["variants"]}
        self.assertEqual(variants["UD-IQ1_S"]["size"], 30)
        self.assertEqual(len(variants["UD-IQ1_S"]["files"]), 3)
        self.assertIn("Q4_K_M", variants)
        self.assertNotIn("Q8_0", variants, "drafters are not standalone variants")


class LocalApiGuardTests(unittest.TestCase):
    """Other websites in the user's browser must not drive the local API."""

    @classmethod
    def setUpClass(cls):
        import http.client
        import socket
        from talos import server
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.srv = server.Server(("127.0.0.1", cls.port), server.Handler)
        import threading
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.http = http.client

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def req(self, method, path, headers=None, body=None):
        c = self.http.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    def test_own_ui_allowed(self):
        h = {"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"}
        self.assertEqual(self.req("GET", "/api/settings", h), 200)

    def test_foreign_origin_blocked(self):
        h = {"Origin": "https://evil.example", "Content-Type": "application/json"}
        self.assertEqual(self.req("POST", "/api/settings", h, '{"backend_path": "C:/x.exe"}'), 401)

    def test_simple_cross_site_post_blocked(self):
        self.assertEqual(self.req("POST", "/api/settings", {"Content-Type": "text/plain"}, '{"port": 1}'), 401)

    def test_dns_rebinding_blocked(self):
        self.assertEqual(self.req("GET", "/api/status", {"Host": f"evil.example:{self.port}"}), 401)


class LocalServerTests(LocalApiGuardTests):
    """The LM Studio-style server: inference endpoints only, its own key, web pages need CORS."""

    @classmethod
    def setUpClass(cls):
        import http.client
        import socket
        import threading
        from talos import apiserver, config, server
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.config = config
        cls.srv = server.Server(("127.0.0.1", cls.port), apiserver.ApiHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.http = http.client

    def tearDown(self):
        self.config.update({"server_auth": False, "server_key": "", "server_cors": False})

    # the inherited guard tests run here too; on this port the management API does not exist (404)
    def test_own_ui_allowed(self):
        self.assertEqual(self.req("GET", "/v1/models"), 200)

    def test_foreign_origin_blocked(self):
        self.assertEqual(self.req("GET", "/v1/models", {"Origin": "https://evil.example"}), 403)

    def test_simple_cross_site_post_blocked(self):
        h = {"Origin": "https://evil.example", "Content-Type": "text/plain"}
        self.assertEqual(self.req("POST", "/v1/chat/completions", h, '{"messages": []}'), 403)

    def test_dns_rebinding_blocked(self):
        self.assertEqual(self.req("GET", "/v1/models", {"Host": f"evil.example:{self.port}"}), 403)

    def test_management_api_absent(self):
        self.assertEqual(self.req("GET", "/api/settings"), 404)
        self.assertEqual(self.req("POST", "/api/settings", {"Content-Type": "application/json"}, '{"port": 1}'), 404)

    def test_api_key(self):
        self.config.update({"server_auth": True, "server_key": "talos-test-key"})
        self.assertEqual(self.req("GET", "/v1/models"), 401)
        self.assertEqual(self.req("GET", "/v1/models", {"Authorization": "Bearer wrong"}), 401)
        self.assertEqual(self.req("GET", "/v1/models", {"Authorization": "Bearer talos-test-key"}), 200)

    def test_cors_allows_web_apps_when_on(self):
        self.config.update({"server_cors": True})
        self.assertEqual(self.req("GET", "/v1/models", {"Origin": "https://app.example"}), 200)

    def test_no_model_is_a_clear_error(self):
        h = {"Content-Type": "application/json"}
        self.assertEqual(self.req("POST", "/v1/chat/completions", h, '{"model": "nope", "messages": []}'), 404)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        from talos import config
        self.saved = {k: config.get(k) for k in ("update_channel", "github_token")}
        self.env = {k: os.environ.pop(k, None) for k in ("TALOS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")}

    def tearDown(self):
        from talos import config, update
        config.update(self.saved)
        for k, v in self.env.items():
            if v is not None:
                os.environ[k] = v
        update._tok.update(at=0.0, token=None, source=None)

    def test_version_order(self):
        from talos.update import vkey
        order = ["0.1.9", "0.2.0-dev.3", "0.2.0-dev.12", "0.2.0", "v0.2.1-dev.1", "0.10.0"]
        self.assertEqual(sorted(order, key=vkey), order)
        self.assertEqual(vkey("nonsense"), (0, 0, 0, 0, 0))

    def test_channel_follows_build_unless_set(self):
        from talos import config, update
        config.update({"update_channel": ""})
        self.assertEqual(update.channel(), "main")   # a source checkout follows main
        config.update({"update_channel": "dev"})
        self.assertEqual(update.channel(), "dev")
        config.update({"update_channel": "bogus"})
        self.assertEqual(update.channel(), "main")

    def test_token_order_and_masking(self):
        from talos import config, update
        update._tok.update(at=time.time(), token="borrowed", source="gh")   # pretend gh answered
        config.update({"github_token": ""})
        self.assertEqual(update.token(), ("borrowed", "gh"))
        os.environ["GH_TOKEN"] = "from-env"
        self.assertEqual(update.token(), ("from-env", "environment"))
        config.update({"github_token": "github_pat_secret1234"})
        self.assertEqual(update.token(), ("github_pat_secret1234", "settings"))
        view = config.public_view()
        self.assertNotIn("secret", view["github_token"])
        self.assertTrue(view["github_token"].endswith("1234") and view["github_token_set"])
        self.assertNotIn("borrowed", json.dumps(update.status()))           # a borrowed token is never shown

    def test_dev_needs_a_token(self):
        from talos import config, update
        config.update({"github_token": ""})
        update._tok.update(at=time.time(), token=None, source=None)
        with self.assertRaises(update.UpdateError) as cm:
            update.check("dev")
        self.assertIn("private", str(cm.exception))

    def test_installer_check(self):
        from talos import update
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "x.exe")
            f.write_bytes(b"MZ" + b"0" * 10)
            import hashlib
            good = "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertTrue(update._sha_ok(f, good))
            self.assertFalse(update._sha_ok(f, "sha256:" + "0" * 64))
            self.assertTrue(update._sha_ok(f, ""))


class VisionTests(unittest.TestCase):
    def test_pick_mmproj(self):
        from talos.downloads import pick_mmproj
        files = [{"path": "mmproj-Q4_K.gguf", "size": 300}, {"path": "mmproj-F32.gguf", "size": 1600},
                 {"path": "sub/mmproj-F16.gguf", "size": 800}, {"path": "mmproj-BF16.gguf", "size": 800},
                 {"path": "mmproj-Q8_0.gguf", "size": 450}]
        self.assertEqual(pick_mmproj(files)["path"], "mmproj-BF16.gguf")      # root, 16-bit
        self.assertEqual(pick_mmproj(files[:2])["path"], "mmproj-Q4_K.gguf")  # smallest beats F32
        self.assertEqual(pick_mmproj([files[2]])["path"], "sub/mmproj-F16.gguf")

    def test_projector_only_when_on_and_present(self):
        from talos import config, runtime
        with tempfile.TemporaryDirectory() as d:
            mm = Path(d, "mmproj-F16.gguf")
            mm.write_bytes(b"GGUF")
            m = {"mmproj": str(mm)}
            old = config.get("vision")
            try:
                config.update({"vision": True})
                self.assertEqual(runtime.vision_projector(m), str(mm))
                self.assertIsNone(runtime.vision_projector(m, {"vision": False}))  # turned off by a repair
                self.assertIsNone(runtime.vision_projector({"mmproj": str(Path(d, "gone.gguf"))}))
                self.assertIsNone(runtime.vision_projector({}))
                config.update({"vision": False})
                self.assertIsNone(runtime.vision_projector(m))
            finally:
                config.update({"vision": old})

    def test_vision_failures_are_diagnosed(self):
        from talos.runtime import diagnose
        bad = ["clip_init: failed to load model 'mmproj.gguf'", "srv load_model: failed to load multimodal model"]
        self.assertEqual(diagnose(bad, 1, False)[0], "vision")
        ok = ["clip_model_loader: model name: Qwen4", "load_hparams: projector: qwen3vl_merger",
              "srv load_model: loaded multimodal model, 'mmproj.gguf'"]
        self.assertNotEqual(diagnose(ok + ["error: unknown model architecture: 'foo'"], 1, False)[0], "vision")


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- MoE expert cache (Strata method)

def big_moe() -> ModelInfo:
    return fake_moe(n_layer=16, expert_gb=2.0, core_mb=150)    # ~32 GB of routed experts, ~3 GB dense core


class MoeCacheTests(unittest.TestCase):
    def test_backend_family(self):
        self.assertEqual(planner.backend_family("cuda-13.5"), "cuda")
        self.assertEqual(planner.backend_family("rocm"), "cuda")     # HIP shares the CUDA code path
        self.assertEqual(planner.backend_family("vulkan"), "host")
        self.assertEqual(planner.backend_family(""), "host")

    def test_nvidia_uses_the_cache_when_experts_spill(self):
        p = planner.plan(big_moe(), machine(vram_gb=24, ram_gb=64),
                         planner.PlanOptions(ctx=4096, backend="cuda-13.5", moe_cache_ok=True))
        self.assertEqual(p.strategy, "cache")
        self.assertGreater(p.moe_cache_mib, 1024)
        self.assertIn("static", p.alternatives)                       # it compared both
        self.assertGreaterEqual(p.estimate["tok_s"], p.alternatives["static"])
        self.assertTrue(p.no_repack)
        rx = re.compile(p.overrides[0].rsplit("=", 1)[0])
        self.assertTrue(all(rx.search(f"blk.{i}.ffn_up_exps.weight") for i in range(16)), "all experts in host memory")
        self.assertFalse(rx.search("blk.0.attn_q.weight"), "the spine stays on the GPU")
        args = planner.build_args(p, "m.gguf", {"-ot", "--moe-cache-mib", "--no-repack"}, 9000)
        self.assertEqual(args[args.index("--moe-cache-mib") + 1], str(p.moe_cache_mib))
        self.assertLessEqual(p.tiers["vram"], 24 * GB)

    def test_no_cache_without_backend_support(self):
        p = planner.plan(big_moe(), machine(vram_gb=24, ram_gb=64),
                         planner.PlanOptions(ctx=4096, backend="cuda-13.5", moe_cache_ok=False))
        self.assertEqual(p.strategy, "static")
        self.assertEqual(p.moe_cache_mib, 0)
        args = planner.build_args(p, "m.gguf", {"-ot", "--moe-cache-mib"}, 9000)
        self.assertNotIn("--moe-cache-mib", args)

    def test_forced_off_and_on(self):
        hw = machine(vram_gb=24, ram_gb=64)
        off = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="vulkan", moe_cache_ok=True, moe_cache="off"))
        self.assertEqual(off.strategy, "static")
        on = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="vulkan", moe_cache_ok=True, moe_cache="on"))
        self.assertEqual(on.strategy, "cache")

    def test_everything_fits_needs_no_cache(self):
        p = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24),
                         planner.PlanOptions(ctx=4096, backend="cuda-13.5", moe_cache_ok=True))
        self.assertEqual(p.strategy, "static")
        self.assertEqual(p.moe_cache_mib, 0)

    def test_verdicts(self):
        fits = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24), planner.PlanOptions(ctx=4096))
        self.assertEqual(fits.verdict, "fits")
        host = planner.plan(big_moe(), machine(vram_gb=8, ram_gb=64), planner.PlanOptions(ctx=4096))
        self.assertEqual(host.verdict, "fits with a host tier")
        ssd = planner.plan(fake_moe(n_layer=16, expert_gb=4), machine(vram_gb=8, ram_gb=16), planner.PlanOptions())
        self.assertEqual(ssd.verdict, "I/O dependent")

    def test_driver_buffer_limit_caps_the_cache(self):
        # AMD's Windows Vulkan driver allows 2 GiB per buffer; here 1 GB against ~32 GB of experts. llama.cpp gives
        # the cache one buffer per expert tensor (three equal ones here), so the cache can be ~3 GB at most and the
        # rest of the GPU should hold whole layers' experts instead of being left empty.
        hw = machine(vram_gb=24, ram_gb=64)
        free = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="vulkan", moe_cache_ok=True,
                                                                moe_cache="on"))
        p = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="vulkan", moe_cache_ok=True,
                                                             moe_cache="on", gpu_max_buffer=1 * GB))
        self.assertGreater(free.moe_cache_mib * MB / 3, 1 * GB, "without a limit the buffers would be too big")
        self.assertEqual(p.strategy, "cache")
        self.assertLessEqual(p.moe_cache_mib * MB / 3, 1 * GB)
        self.assertGreater(p.moe_cache_mib, 512)
        self.assertTrue(any("at most 1 GB in one buffer" in w for w in p.warnings), p.warnings)
        rx = re.compile("|".join(o.rsplit("=", 1)[0] for o in p.overrides))
        self.assertFalse(rx.search("blk.0.ffn_up_exps.weight"), "the first layers' experts live on the GPU")
        self.assertTrue(rx.search("blk.15.ffn_up_exps.weight"), "the last layers' experts stay in host memory")
        self.assertGreater(p.tiers["vram"], free.tiers["vram"] * 0.8, "the GPU is still used")
        self.assertLessEqual(p.tiers["vram"], 24 * GB)

    def test_no_limit_no_change(self):
        hw = machine(vram_gb=24, ram_gb=64)
        a = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="cuda-13.5", moe_cache_ok=True))
        b = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="cuda-13.5", moe_cache_ok=True,
                                                             gpu_max_buffer=1 << 40))
        self.assertEqual((a.strategy, a.moe_cache_mib, a.overrides), (b.strategy, b.moe_cache_mib, b.overrides))

    def test_load_mode_and_one_override_list(self):
        new_help = "-ot,   --override-tensor <tensor name pattern>=<buffer type>,...\n-lm,   --load-mode MODE"
        new_caps = {"-ot", "--load-mode", "-lm", "--no-repack"}
        # bigger than RAM: llama.cpp's own choice would copy the CPU experts into RAM, so Talos memory-maps
        big = planner.plan(fake_moe(n_layer=16, expert_gb=4), machine(vram_gb=8, ram_gb=16), planner.PlanOptions())
        big.overrides = [r"blk\.(?:3)\.(?:ffn_up_exps)\.=CPU", r"blk\.(?:4|5)\.ffn_[a-z_]+_exps\.=CPU"]
        args = planner.build_args(big, "m.gguf", new_caps, 9000, new_help)
        self.assertEqual(args.count("-ot"), 1, "newer builds keep only the last of repeated -ot flags")
        self.assertEqual(args[args.index("-ot") + 1], ",".join(big.overrides))
        self.assertEqual(args[args.index("--load-mode") + 1], "mmap")
        old = planner.build_args(big, "m.gguf", {"-ot"}, 9000, "")
        self.assertEqual(old.count("-ot"), 2)
        self.assertNotIn("--load-mode", old)
        # everything on the GPU: leave the choice to llama.cpp, unless a repair forced it
        small = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24), planner.PlanOptions(ctx=4096))
        self.assertNotIn("--load-mode", planner.build_args(small, "m.gguf", new_caps, 9000, new_help))
        forced = planner.plan(fake_moe(n_layer=4, expert_gb=0.5), machine(vram_gb=24),
                              planner.PlanOptions(ctx=4096, load_mode="mmap"))
        args = planner.build_args(forced, "m.gguf", new_caps, 9000, new_help)
        self.assertEqual(args[args.index("--load-mode") + 1], "mmap")


# --------------------------------------------------------------------------- self-repair

class DiagnoseTests(unittest.TestCase):
    def setUp(self):
        from talos import runtime
        self.rt = runtime

    def kind(self, lines, code=None, oom=False):
        return self.rt.diagnose(lines, code, oom)[0]

    def test_patterns(self):
        self.assertEqual(self.kind(["load_tensors: ...", "error: unknown argument: --moe-cache-mib"]), "flag")
        self.assertEqual(self.rt.diagnose(["error: invalid argument: --foo-bar"], 1, False), ("flag", "--foo-bar"))
        self.assertEqual(self.kind(["llama_model_load: error loading model: unknown model architecture: 'newarch'"]), "arch")
        self.assertEqual(self.kind(["gguf_init_from_file: tensor 'blk.3.ffn_up' data is not within the file bounds"]), "corrupt")
        self.assertEqual(self.kind(["ggml_vulkan: No devices found."]), "gpu")
        self.assertEqual(self.kind(["MoE cache requires a GPU backend"]), "moe_cache")
        self.assertEqual(self.kind(["ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB on device 0: "
                                    "cudaMalloc failed: out of memory"]), "oom")
        self.assertEqual(self.kind(["nothing useful"], oom=True), "oom")
        # the two failures behind a DeepSeek V4.1 load on an AMD Strix Halo, from the llama.cpp log
        self.assertEqual(self.kind([
            "ggml_vulkan: Device memory allocation of size 11831040000 failed.",
            "ggml_vulkan: Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory",
            "E ggml_backend_buft_alloc_buffer_n_default: failed to allocate Vulkan0 buffer of size 11831040000",
            "E llama_init_from_model: failed to initialize the context: failed to allocate buffer for MoE cache",
            "E srv    load_model: failed to create_context with model 'x.gguf'"], oom=True), "buffer_limit")
        self.assertEqual(self.kind([
            "load_tensors: loading model tensors, this can take a while... (load_mode = none)",
            "E ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 110595290400",
            "E ggml_backend_buft_alloc_buffer_n_default: failed to allocate CPU buffer of size 110595290400",
            "E llama_model_load: error loading model: unable to allocate CPU buffer"], oom=True), "host_ram")
        self.assertEqual(self.kind([
            "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
            "E ggml_backend_buft_alloc_buffer_n_default: failed to allocate Vulkan0 buffer of size 1029331096",
            "E llama_model_load: error loading model: unable to allocate Vulkan0 buffer"], oom=True), "oom")

    def test_hardware_counters_never_raise(self):
        from talos import hardware
        a = hardware.disk_read_bytes()
        self.assertIsInstance(a, int)
        self.assertGreaterEqual(hardware.disk_read_bytes(), a)
        self.assertIsInstance(hardware.vulkan_buffer_limit(), int)

    def test_page_file_warning(self):
        from unittest import mock
        from talos import hardware
        hw = machine(vram_gb=96, ram_gb=32)
        hw.gpus[0].integrated = True        # an AMD Ryzen AI Max iGPU: its GPU memory counts against commit
        p = planner.plan(big_moe(), hw, planner.PlanOptions(ctx=4096, backend="vulkan"))
        need = p.tiers["vram"] + p.kv_bytes + p.compute_bytes
        with mock.patch.object(self.rt.sys, "platform", "win32"):
            with mock.patch.object(hardware, "commit", return_value=(88 * GB, need - 20 * GB)):
                w = self.rt.commit_warning(p, hw)
            self.assertIn("page file", w)
            want = int(w.split("at least ")[1].split(" GB")[0])
            self.assertGreaterEqual(want * GB, 56 * GB + 20 * GB + 8 * GB, "the page file has to cover the gap")
            self.assertEqual(want % 16, 0)
            with mock.patch.object(hardware, "commit", return_value=(200 * GB, need + 10 * GB)):
                self.assertEqual(self.rt.commit_warning(p, hw), "", "enough room: no warning")
            hw.gpus[0].integrated = False   # a discrete card's memory isn't charged to Windows' commit
            with mock.patch.object(hardware, "commit", return_value=(88 * GB, 10 * GB)):
                self.assertEqual(self.rt.commit_warning(p, hw), "")

    def test_exit_codes(self):
        self.assertEqual(self.kind([], -1073741515), "dll")            # 0xC0000135: a DLL is missing
        self.assertEqual(self.kind(["Windows could not start llama-server.exe"], self.rt.NO_START), "dll")
        self.assertEqual(self.kind([], -1073741819), "crash")          # access violation

    def test_without_flags(self):
        args = ["-m", "x.gguf", "--moe-cache-mib", "512", "--no-repack", "-ot", "a=CPU", "--jinja"]
        self.assertEqual(self.rt._without_flags(args, {"--moe-cache-mib"}),
                         ["-m", "x.gguf", "--no-repack", "-ot", "a=CPU", "--jinja"])
        self.assertEqual(self.rt._without_flags(args, {"--no-repack", "--jinja"}),
                         ["-m", "x.gguf", "--moe-cache-mib", "512", "-ot", "a=CPU"])

    def test_engine_version_formats(self):
        from talos import backend
        self.assertEqual(backend.parse_version("version: 13304 (2dbf557c4)\nbuilt with MSVC"), "b13304")
        self.assertEqual(backend.parse_version("version: 1.1.1-dev (build 13304, commit 2dbf557c4)"), "b13304")
        self.assertEqual(backend.parse_version("garbage"), "")


# --------------------------------------------------------------------------- one-step get

class GetterTests(unittest.TestCase):
    def setUp(self):
        from talos import getter
        self.g = getter

    def test_references(self):
        g = self.g
        for t in ("https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "hf.co/bartowski/x-GGUF",
                  "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M", "bartowski/granite-3.1-1b-a400m-instruct-GGUF", "C:/models/x.gguf"):
            self.assertTrue(g.looks_like_ref(t), t)
        for t in ("what is 2+2?", "hello there", "explain MoE models to me", "/help", ""):
            self.assertFalse(g.looks_like_ref(t), t)

    def test_parse(self):
        g = self.g
        self.assertEqual(g.parse("unsloth/X-GGUF:Q4_K_M"), {"kind": "repo", "repo": "unsloth/X-GGUF", "quant": "Q4_K_M"})
        p = g.parse("https://huggingface.co/a/b/blob/main/sub/model-Q6_K.gguf")
        self.assertEqual((p["kind"], p["repo"], p["file"]), ("repo", "a/b", "sub/model-Q6_K.gguf"))
        self.assertEqual(g.parse("https://huggingface.co/a/b/tree/main")["repo"], "a/b")
        self.assertEqual(g.parse("qwen3 30b a3b"), {"kind": "search", "query": "qwen3 30b a3b"})
        self.assertEqual(g.parse("C:/definitely/not/here.gguf")["kind"], "missing")

    def test_pick_variant(self):
        def v(label, gb_, verdict):
            return {"label": label, "key": label, "size": int(gb_ * GB), "fit": {"verdict": verdict}}
        vs = [v("Q2_K", 10, "vram"), v("Q4_K_M", 18, "vram"), v("Q8_0", 30, "ram"), v("F16", 20, "vram"), v("Q6_K", 25, "ram")]
        best, why = self.g.pick_variant(vs)
        self.assertEqual(best["label"], "Q4_K_M")                     # biggest that fits VRAM, never F16 by default
        self.assertIn("GPU memory", why)
        self.assertEqual(self.g.pick_variant(vs, "q8_0")[0]["label"], "Q8_0")
        streams = [v("IQ1_S", 233, "stream"), v("Q2_K", 300, "stream"), v("Q4_K_M", 500, "nodisk")]
        best, why = self.g.pick_variant(streams)
        self.assertEqual(best["label"], "IQ1_S")                      # nothing fits: the smallest streams best
        self.assertIn("SSD", why)
        self.assertEqual(self.g.pick_variant([v("Q4_K_M", 500, "nodisk")])[0], None)


# --------------------------------------------------------------------------- GGUFs from other apps

def write_gguf(path: Path, kv: dict | None = None, tensors: list | None = None) -> Path:
    """A tiny but valid GGUF v3 file. kv values: int (u32), str. tensors: [(name, shape, ggml_type)] (F32 data)."""
    import struct
    path.parent.mkdir(parents=True, exist_ok=True)
    kv = {"general.architecture": "llama", **(kv or {})}
    tensors = tensors or [("token_embd.weight", (8, 4), 0)]

    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += s(k) + (struct.pack("<II", 4, v) if isinstance(v, int) else struct.pack("<I", 8) + s(v))
    off, data = 0, b""
    for name, shape, tt in tensors:
        n = 1
        for d in shape:
            n *= d
        out += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", tt, off)
        data += b"\0" * (n * 4)
        off += n * 4
    out += b"\0" * ((-len(out)) % 32)
    path.write_bytes(out + data)
    return path


class FinderTests(unittest.TestCase):
    """LM Studio, Ollama, HF cache and Downloads layouts; never deleting other apps' files."""

    def setUp(self):
        import json
        from unittest import mock
        from talos import config, finder, models
        self.finder, self.models, self.config = finder, models, config
        self.home = Path(tempfile.mkdtemp(prefix="talos-home-"))
        env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_CACHE", "HF_HOME", "OLLAMA_MODELS")}
        env.update(TALOS_FINDER_HOME=str(self.home), APPDATA=str(self.home / "Roaming"), LOCALAPPDATA=str(self.home / "Local"))
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()
        self.small = mock.patch.object(finder, "MIN_SIZE", 0)
        self.small.start()
        h = self.home
        lms = h / "Elsewhere" / "lms-models"  # LM Studio lets people move its folder
        (h / ".lmstudio").mkdir()
        (h / ".lmstudio" / "settings.json").write_text(json.dumps({"downloadsFolder": str(lms)}), encoding="utf-8")
        self.lm = write_gguf(lms / "owner" / "repo" / "Model-Q4_K_M.gguf")
        write_gguf(lms / "owner" / "repo" / "mmproj-Model-F16.gguf")
        self.big1 = write_gguf(lms / "o2" / "r2" / "Big-Q2_K-00001-of-00002.gguf")
        self.big2 = write_gguf(lms / "o2" / "r2" / "Big-Q2_K-00002-of-00002.gguf", kv={"split.no": 1})
        write_gguf(h / ".cache" / "huggingface" / "hub" / "models--a--b" / "snapshots" / "abc" / "b-Q8_0.gguf")
        om = h / ".ollama" / "models"
        self.blob = write_gguf(om / "blobs" / "sha256-abc", kv={"general.file_type": 15})
        man = om / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "30b"
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc"}]}), encoding="utf-8")
        self.loose = write_gguf(h / "Downloads" / "loose-Q5_K_M.gguf")
        (h / "Downloads" / "notes.txt").write_text("x")
        finder.forget()
        for f in (finder._hidden_file(), models._external_file()):
            f.unlink(missing_ok=True)

    def tearDown(self):
        self.small.stop()
        self.env.stop()
        self.finder.forget()

    def test_scan_finds_every_app(self):
        got = {Path(x["path"]).name: x for x in self.finder.scan(force=True)}
        self.assertEqual(set(got), {"Model-Q4_K_M.gguf", "Big-Q2_K-00001-of-00002.gguf", "b-Q8_0.gguf", "sha256-abc", "loose-Q5_K_M.gguf"})
        self.assertEqual(got["Model-Q4_K_M.gguf"]["app"], "LM Studio")
        self.assertEqual(got["Model-Q4_K_M.gguf"]["repo"], "owner/repo")
        self.assertEqual(got["b-Q8_0.gguf"]["repo"], "a/b")
        self.assertEqual((got["sha256-abc"]["app"], got["sha256-abc"]["name"]), ("Ollama", "qwen3:30b"))
        self.assertEqual(got["loose-Q5_K_M.gguf"]["app"], "Downloads")

    def test_models_list_them_in_place(self):
        ms = {Path(m["path"]).name: m for m in self.models.scan()}
        lm = ms["Model-Q4_K_M.gguf"]
        self.assertEqual((lm["source"], lm["quant"], lm["external"]), ("LM Studio", "Q4_K_M", True))
        self.assertTrue(lm["mmproj"].endswith("mmproj-Model-F16.gguf"))
        self.assertEqual((ms["Big-Q2_K-00001-of-00002.gguf"]["parts"], ms["Big-Q2_K-00001-of-00002.gguf"]["complete"]), (2, True))
        self.assertEqual(ms["sha256-abc"]["quant"], "Q4_K_M")          # from the GGUF header, not the name
        self.assertEqual(ms["sha256-abc"]["name"], "qwen3:30b")
        self.assertIsNone(ms["loose-Q5_K_M.gguf"]["drafter"])

    def test_remove_hides_and_never_deletes(self):
        self.models.delete(str(self.lm))
        self.assertTrue(self.lm.exists())
        self.assertNotIn(str(self.lm), [m["path"] for m in self.models.scan()])
        self.assertEqual(self.finder.unhide_all(), 1)
        self.assertIn(str(self.lm), [m["path"] for m in self.models.scan()])

    def test_setting_off(self):
        self.config.update({"find_other_apps": False})
        try:
            self.assertFalse([m for m in self.models.scan() if m["source"] not in ("talos", "added")])
        finally:
            self.config.update({"find_other_apps": True})

    def _safetensors(self, repo: str, files: list[str], index: list[str] | None = None, cfg: str = "{}") -> Path:
        import json
        d = self.home / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--"))
        snap = d / "snapshots" / "rev1"
        snap.mkdir(parents=True)
        (d / "refs").mkdir()
        (d / "refs" / "main").write_text("rev1")
        (snap / "config.json").write_text(cfg)
        for f in files:
            (snap / f).write_bytes(b"x" * 10)
        if index is not None:
            (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"t{i}": f for i, f in enumerate(index)}}))
        self.finder.forget()
        return snap

    def test_vllm_models_are_listed(self):
        shards = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
        snap = self._safetensors("Qwen/Big-FP8", shards, index=shards)
        self._safetensors("o/half", shards[:2], index=shards)                     # still downloading
        self._safetensors("o/nohalf", shards[:2])                                 # no index, a shard short
        self._safetensors("o/small", ["model.safetensors"], cfg='{"torch_dtype": "bfloat16"}')
        (self.home / ".cache" / "huggingface" / "hub" / "models--o--cfgonly" / "snapshots" / "r").mkdir(parents=True)
        ms = {m["id"]: m for m in self.models.scan() if m.get("engine") == "vllm"}
        self.assertEqual(set(ms), {"Qwen/Big-FP8", "o/small"})
        big = ms["Qwen/Big-FP8"]
        self.assertEqual((big["name"], big["quant"], big["size"], big["parts"], big["path"]), ("Big-FP8", "FP8", 30, 3, str(snap)))
        self.assertEqual((big["complete"], big["external"], big["repo"]), (True, True, "Qwen/Big-FP8"))
        self.assertEqual(ms["o/small"]["quant"], "BF16")
        self.assertEqual(self.models.find("Qwen/Big-FP8")["engine"], "vllm")
        self.assertIsNone(self.models.find("b-Q8_0").get("engine"))               # the GGUF in the same cache
        self.config.update({"find_other_apps": False})                            # that switch is about GGUFs
        try:
            self.assertIn("Qwen/Big-FP8", [m["id"] for m in self.models.scan()])
        finally:
            self.config.update({"find_other_apps": True})

    def test_vllm_model_hides_and_stays(self):
        snap = self._safetensors("Qwen/Big-FP8", ["model.safetensors"])
        self.models.delete("Qwen/Big-FP8")
        self.assertTrue((snap / "model.safetensors").exists())
        self.assertIsNone(self.models.find("Qwen/Big-FP8"))
        self.finder.unhide_all()
        self.assertIsNotNone(self.models.find("Qwen/Big-FP8"))

    def test_loading_one_starts_vllm(self):
        from unittest import mock
        from talos.runtime import ENGINE
        self._safetensors("Qwen/Big-FP8", ["model.safetensors"])
        with mock.patch.object(ENGINE, "load_vllm") as lv:
            ENGINE.load("Qwen/Big-FP8", {"ctx": 8192, "gpu_layers": 3})
        lv.assert_called_once_with("Qwen/Big-FP8", {"ctx": 8192})
        from talos import apiserver
        self.assertNotIn("Qwen/Big-FP8", [m["model_id"] for m in apiserver.available()])

    def test_add_external(self):
        self.assertEqual(self.models.add_external(str(self.big2))["path"], str(self.big1))  # part 2 -> part 1
        txt = self.home / "Downloads" / "notes.txt"
        with self.assertRaises(ValueError):
            self.models.add_external(str(txt))
        with self.assertRaises(ValueError):
            self.models.add_external(str(self.home / "nope.gguf"))
        other = write_gguf(self.home / "Desk" / "mine.gguf")
        m = self.models.add_external(f'"{other}"')                     # pasted with quotes from Explorer
        self.assertEqual((m["source"], m["path"]), ("added", str(other)))
        self.models.delete(m["id"])
        self.assertTrue(other.exists())

    def test_locate_dropped_file(self):
        self.assertEqual(self.finder.locate("loose-Q5_K_M.gguf", self.loose.stat().st_size), str(self.loose))
        self.assertIsNone(self.finder.locate("loose-Q5_K_M.gguf", 12345, budget=0.2))
        self.assertEqual(self.finder.locate(self.big2.name, self.big2.stat().st_size), str(self.big2))  # split part 2

    def test_header_summary(self):
        p = write_gguf(self.home / "moe.gguf", kv={"general.architecture": "qwen3moe", "general.file_type": 7,
                                                   "qwen3moe.expert_count": 8, "qwen3moe.expert_used_count": 2},
                       tensors=[("token_embd.weight", (4, 4), 0), ("blk.0.ffn_up_exps.weight", (4, 4, 8), 0)])
        s = __import__("talos.gguf", fromlist=["x"]).read_local(p).summary()
        self.assertEqual((s["quant"], s["params"], s["active_params"]), ("Q8_0", 16 + 128, 32))  # embeddings are lookups
        self.assertEqual(s["bpw"], 32.0)
        self.assertEqual(s["mix"][0]["type"], "F32")


class _FakeHub:
    """A tiny stand-in for Hugging Face: /resolve/<name> redirects to an expiring /cdn/<name> link that
    serves byte ranges over kept-alive connections, with switches for slow, stalling and refusing."""

    def __init__(self, files: dict[str, bytes]):
        import http.server
        import threading
        import urllib.parse
        hub_ = self
        self.files, self.lock = files, threading.Lock()
        self.resolves = self.requests = self.served = self.conns = 0
        self.link_life = 3600
        self.rate = 0              # bytes/s per connection (0 = unthrottled)
        self.slow_conns: set[int] = set()   # connection numbers that crawl at 64 KB/s
        self.stall_at: int | None = None    # the first answer starting past this offset stalls half-way
        self.stalled = False
        self.missing: set[str] = set()
        self.asked: list[tuple[str, int, int]] = []   # (file, start, end) of every range requested

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def setup(self):
                super().setup()
                with hub_.lock:
                    hub_.conns += 1
                    self.n = hub_.conns

            def do_GET(self):
                u = urllib.parse.urlsplit(self.path)
                if u.path.startswith("/resolve/"):
                    name = u.path[len("/resolve/"):]
                    with hub_.lock:
                        hub_.resolves += 1
                    if name in hub_.missing:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(302)
                    self.send_header("Location", f"/cdn/{name}?Expires={int(time.time() + hub_.link_life)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                name = u.path[len("/cdn/"):]
                exp = int(urllib.parse.parse_qs(u.query)["Expires"][0])
                if exp < time.time():
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = hub_.files[name]
                a, b = (int(x) for x in self.headers["Range"].split("=")[1].split("-"))
                body = data[a:b + 1]
                with hub_.lock:
                    hub_.requests += 1
                    hub_.asked.append((name, a, a + len(body)))
                    stall = hub_.stall_at is not None and a > hub_.stall_at and not hub_.stalled
                    hub_.stalled = hub_.stalled or stall
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{a + len(body) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                rate = 64 * 1024 if self.n in hub_.slow_conns else hub_.rate
                step = 16 * 1024
                try:
                    for i in range(0, len(body), step):
                        if stall and i >= len(body) // 2:
                            time.sleep(8)  # hold the connection open and send nothing
                            return
                        self.wfile.write(body[i:i + step])
                        with hub_.lock:
                            hub_.served += len(body[i:i + step])
                        if rate:
                            time.sleep(step / rate)
                except OSError:
                    pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.srv.handle_error = lambda *a: None  # the client hanging up mid-answer is part of the tests
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class DownloadEngineTests(unittest.TestCase):
    def setUp(self):
        import hashlib
        import random
        from talos import config, downloads
        self.d, self.config, self.sha = downloads, config, lambda b: hashlib.sha256(b).hexdigest()
        self.saved = {k: getattr(downloads, k) for k in
                      ("PIECE", "MIN_SPLIT", "READ", "READ_TIMEOUT", "STALL", "LINK_MARGIN", "SLOW_AFTER")}
        downloads.PIECE, downloads.MIN_SPLIT, downloads.READ = 1 * MB, 64 * 1024, 64 * 1024
        downloads.READ_TIMEOUT, downloads.STALL, downloads.LINK_MARGIN, downloads.SLOW_AFTER = 1.5, 5.0, 0.0, 1.5
        self.old_conns = config.get("download_connections")
        config.update({"download_connections": 4})
        rnd = random.Random(7)
        self.data = {"m-00001-of-00002.gguf": rnd.randbytes(9 * MB + 123), "m-00002-of-00002.gguf": rnd.randbytes(5 * MB + 7),
                     "mmproj-F16.gguf": rnd.randbytes(1500), "empty.txt": b""}
        self.hub = _FakeHub(self.data)
        self.old_resolve = downloads.hub.resolve_url
        downloads.hub.resolve_url = lambda repo, path, revision="main": f"{self.hub.base}/resolve/{path}"
        self.base = Path(tempfile.mkdtemp(prefix="talos-dl-"))

    def tearDown(self):
        import shutil
        for k, v in self.saved.items():
            setattr(self.d, k, v)
        self.d.hub.resolve_url = self.old_resolve
        self.config.update({"download_connections": self.old_conns})
        self.hub.close()
        shutil.rmtree(self.base, ignore_errors=True)

    def job(self, names=None, sha=True):
        names = names or list(self.data)
        files = [{"path": n, "size": len(self.data[n]), "sha256": self.sha(self.data[n]) if sha else None} for n in names]
        return self.d.Job("org/repo", "Q4", files)

    def check_done(self, names=None):
        for n in names or self.data:
            self.assertEqual((self.base / n).read_bytes(), self.data[n], n)
            self.assertFalse((self.base / (n + ".part")).exists())
            self.assertFalse((self.base / (n + ".part.json")).exists())

    def test_ranges(self):
        d = self.d
        self.assertEqual(d._merge([[5, 9], [0, 3], [3, 4], [8, 12], [20, 20]]), [[0, 4], [5, 12]])
        self.assertEqual(d._gaps([[0, 4], [5, 12]], 15), [[4, 5], [12, 15]])
        self.assertEqual(d._prefix([[0, 4], [5, 12]]), 4)
        self.assertEqual(d._prefix([[1, 4]]), 0)
        v1 = {"size": 100, "segments": [[0, 50, 20], [50, 100, 0]]}
        self.assertEqual(d._state_ranges(v1, 100), [[0, 20]])
        self.assertEqual(d._state_ranges({"v": 2, "size": 100, "have": [[10, 30], [0, 10]]}, 100), [[0, 30]])
        self.assertEqual(d._state_ranges(v1, 99), [])  # a different file now: start over

    def test_downloads_every_file_and_checks_it(self):
        j = self.job()
        self.d._Transfer(j, self.base).run()
        self.check_done()
        self.assertEqual(self.hub.resolves, 3)  # one link per file with bytes in it, not one per piece
        self.assertLess(self.hub.conns, 12)     # kept-alive connections, not one per piece
        self.assertLess(self.hub.served, sum(len(b) for b in self.data.values()) + 2 * MB)

    def test_resumes_an_old_style_download(self):
        n = "m-00001-of-00002.gguf"
        data, size = self.data[n], len(self.data[n])
        part = bytearray(size)
        part[0:2 * MB] = data[0:2 * MB]
        part[5 * MB:6 * MB] = data[5 * MB:6 * MB]
        (self.base / (n + ".part")).write_bytes(bytes(part))
        (self.base / (n + ".part.json")).write_text(json.dumps(
            {"size": size, "segments": [[0, 5 * MB, 2 * MB], [5 * MB, size, 1 * MB]]}), encoding="utf-8")
        self.d._Transfer(self.job([n]), self.base).run()
        self.check_done([n])
        for _, a, b in self.hub.asked:  # nothing already on disk was asked for again
            self.assertFalse(a < 2 * MB or (a < 6 * MB and b > 5 * MB), (a, b))

    def test_pause_keeps_progress_in_a_sparse_file(self):
        import threading
        self.hub.rate = 1 * MB
        n = "m-00001-of-00002.gguf"
        j = self.job([n])
        t = threading.Thread(target=self.d._Transfer(j, self.base).run)
        t.start()
        deadline = time.time() + 10  # the first speed reading needs a second of samples; a busy PC is slower
        while time.time() < deadline and not (j.speed > 0.5 * MB and j.phase == "downloading"):
            time.sleep(0.1)
        self.assertEqual(j.phase, "downloading")
        self.assertGreater(j.speed, 0.5 * MB)
        self.assertGreater(j.conns, 0)
        if os.name == "nt":
            self.assertTrue(os.stat(self.base / (n + ".part")).st_file_attributes & 0x200, "part file is not sparse")
        j.stop.set()
        t.join(10)
        self.assertFalse(t.is_alive())
        st = json.loads((self.base / (n + ".part.json")).read_text(encoding="utf-8"))
        kept = sum(b - a for a, b in st["have"])
        self.assertGreater(kept, 1 * MB)
        self.hub.asked.clear()
        self.hub.rate = 0
        j.stop.clear()
        self.d._Transfer(j, self.base).run()
        self.check_done([n])
        for _, a, b in self.hub.asked:  # the resumed run only asked for what was missing
            for ka, kb in st["have"]:
                self.assertFalse(a < kb and b > ka, ((a, b), (ka, kb)))

    def test_a_stalled_connection_is_replaced(self):
        self.hub.stall_at = 3 * MB
        n = "m-00001-of-00002.gguf"
        t0 = time.time()
        self.d._Transfer(self.job([n]), self.base).run()
        self.check_done([n])
        self.assertTrue(self.hub.stalled)
        self.assertLess(time.time() - t0, 15)  # the stalled server holds on for 8 s; waiting it out and retrying is ~20 s

    def test_a_slow_connection_does_not_hold_up_the_end(self):
        self.hub.rate = 2 * MB
        self.hub.slow_conns = {1}  # the first connection crawls at 64 KB/s
        n = "m-00001-of-00002.gguf"
        t0 = time.time()
        self.d._Transfer(self.job([n]), self.base).run()
        self.check_done([n])
        # a 1 MiB piece on the slow connection alone would take 16 s
        self.assertLess(time.time() - t0, 14)

    def test_expired_links_are_renewed(self):
        self.hub.rate = 2 * MB
        self.hub.link_life = 1
        n = "m-00001-of-00002.gguf"
        self.d._Transfer(self.job([n]), self.base).run()
        self.check_done([n])
        self.assertGreater(self.hub.resolves, 1)

    def test_a_checksum_mismatch_removes_the_file(self):
        n = "m-00002-of-00002.gguf"
        j = self.job([n])
        j.files[0]["sha256"] = "0" * 64
        with self.assertRaises(IOError):
            self.d._Transfer(j, self.base).run()
        self.assertFalse((self.base / n).exists())
        self.assertFalse((self.base / (n + ".part")).exists())

    def test_a_missing_file_stops_at_once(self):
        import urllib.error
        n = "m-00002-of-00002.gguf"
        self.hub.missing.add(n)
        t0 = time.time()
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.d._Transfer(self.job([n]), self.base).run()
        self.assertEqual(cm.exception.code, 404)
        self.assertLess(time.time() - t0, 8)  # retrying a 404 with backoff would take well over 10 s


class HardwareProbeTests(unittest.TestCase):
    """The window asks for status every second: the GPU check must never make it wait (NVIDIA PC bug)."""

    def setUp(self):
        from talos import hardware
        self.hw = hardware
        self.saved = (hardware._base, hardware._devs, hardware._cached, hardware._probe_machine)
        self.calls = 0

        def fake_machine():
            self.calls += 1
            h = Hardware(os="test", cpu="cpu", probed_at=time.time(), ram_total=64 * GB, ram_available=48 * GB)
            h.gpus = [GPU("NVIDIA GeForce RTX 4090", "nvidia", 24 * GB, 22 * GB, 24 * GB, False, "CUDA0", 1008)]
            return h
        hardware._base, hardware._devs, hardware._cached = None, [], None
        hardware._probe_machine = fake_machine

    def tearDown(self):
        self.hw._base, self.hw._devs, self.hw._cached, self.hw._probe_machine = self.saved

    def test_device_list_changes_never_repeat_the_slow_probe(self):
        hw = self.hw
        hw.probe()
        dev = {"name": "CUDA0", "desc": "NVIDIA GeForce RTX 4090", "total_mib": 24564, "free_mib": 23000}
        hw.probe(backend_devices=[dev])
        hw.probe(backend_devices=[dict(dev, free_mib=21000)])   # free memory moved
        for _ in range(5):
            hw.probe(backend_devices=[])                          # a build that lists no GPU
        self.assertEqual(self.calls, 1, "the slow probe ran again")
        self.assertEqual([g.name for g in hw.probe().gpus], ["NVIDIA GeForce RTX 4090"],
                         "an empty device list must not hide the GPU nvidia-smi found")
        hw.probe(force=True)
        self.assertEqual(self.calls, 2)

    def test_free_memory_from_llama_cpp_is_merged(self):
        dev = {"name": "CUDA0", "desc": "NVIDIA GeForce RTX 4090", "total_mib": 24564, "free_mib": 20000}
        g = self.hw.probe(backend_devices=[dev]).gpus[0]
        self.assertEqual((g.device, g.vram_free), ("CUDA0", 20000 * 1024 ** 2))

    def test_status_never_waits_for_a_probe(self):
        from talos import backend
        saved = backend.probe_hardware
        started = []

        def slow_probe(force=False):
            started.append(time.time())
            time.sleep(1.5)
            return self.hw.probe()
        backend.probe_hardware = slow_probe
        backend._bg.update(thread=None, done=0.0)
        try:
            t0 = time.time()
            hw, looking = backend.hardware_now()
            self.assertLess(time.time() - t0, 0.5)
            self.assertTrue(looking, "before the first probe the window should say it's looking")
            self.assertEqual(hw.gpus, [])
            backend._bg["thread"].join(5)
            hw, looking = backend.hardware_now()
            self.assertEqual([g.name for g in hw.gpus], ["NVIDIA GeForce RTX 4090"])
            self.assertEqual(len(started), 1, "a second probe started within 2 s of the first")
        finally:
            backend.probe_hardware = saved
            if backend._bg["thread"]:
                backend._bg["thread"].join(5)

    def test_a_build_that_sees_no_gpu_is_asked_once(self):
        from talos import backend, paths
        saved = (backend.active, backend.list_devices)
        asked = []
        backend.active = lambda exclude=None: {"exe": "C:/fake/llama-server.exe", "variant": "cuda-13.5"}
        backend.list_devices = lambda exe: asked.append(exe) or []
        try:
            (paths.cache_dir() / "devices.json").unlink(missing_ok=True)
            for _ in range(4):
                backend.probe_hardware()
            self.assertEqual(len(asked), 1, "llama-server --list-devices ran on every request")
        finally:
            backend.active, backend.list_devices = saved
            (paths.cache_dir() / "devices.json").unlink(missing_ok=True)


class TokenCliTests(unittest.TestCase):
    """talos-cli token: for a PC whose Settings panel won't open, or that only has the terminal."""

    def setUp(self):
        from talos import config
        self.saved = {k: config.get(k) for k in ("update_channel", "github_token")}

    def tearDown(self):
        from talos import config, update
        config.update(self.saved)
        update._tok.update(at=0.0, token=None, source=None)

    def run_cli(self, typed, clear=False, running=False):
        import io
        from unittest import mock
        from rich.console import Console
        from talos import cli, server, update
        calls = []

        class FakeClient:
            def __init__(self, port):
                pass

            def call(self, method, path, body=None, timeout=120):
                calls.append((method, path, body))
                return {"channel": "dev", "channels": [], "current": "0.2.2", "latest": None, "repo": "Darker117/talos-dev"}
        con = Console(file=io.StringIO(), width=120)
        with mock.patch("getpass.getpass", return_value=typed), \
                mock.patch.object(server, "running", return_value=running), \
                mock.patch.object(cli, "Client", FakeClient), \
                mock.patch.object(update, "check", side_effect=lambda chan=None: update.status()):
            rc = cli.token_cli(con, clear, False)
        return rc, calls, con.file.getvalue()

    def test_saves_the_token_and_picks_dev(self):
        from talos import config
        rc, calls, out = self.run_cli("  ghp_TestOnly1234  ")
        self.assertEqual((rc, calls), (0, []))
        self.assertEqual(config.get("github_token"), "ghp_TestOnly1234")
        self.assertEqual(config.get("update_channel"), "dev")
        self.assertIn("…1234", out)
        self.assertNotIn("ghp_TestOnly1234", out, "the token itself must never be printed")

    def test_goes_through_a_running_talos(self):
        from talos import config
        config.update({"github_token": ""})
        rc, calls, _ = self.run_cli("ghp_TestOnly5678", running=True)
        self.assertEqual([c[2] for c in calls], [{"action": "token", "token": "ghp_TestOnly5678"},
                                                 {"action": "channel", "channel": "dev"}])
        self.assertEqual(config.get("github_token"), "", "a running Talos owns its settings: no write behind its back")

    def test_clear_and_empty(self):
        from talos import config
        config.update({"github_token": "ghp_old"})
        self.assertEqual(self.run_cli("")[0], 1)
        self.assertEqual(config.get("github_token"), "ghp_old", "pasting nothing changes nothing")
        self.run_cli("", clear=True)
        self.assertEqual(config.get("github_token"), "")
