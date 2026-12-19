"""Linux support, vLLM setup, named users, the Monitor and the Linux package:  python -m unittest discover -s tests"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TALOS_HOME", tempfile.mkdtemp(prefix="talos-test-"))
os.environ["TALOS_DEV"] = "1"

from talos import apilog, backend, config, hardware, linuxdesk, monitor, update, vllm_engine  # noqa: E402
from talos.hardware import GB, GPU  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import build_wheel  # noqa: E402


def _w(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class LinuxBackends(unittest.TestCase):
    def test_linux_variants(self):
        x64 = backend.ALL_VARIANTS["linux-x64"]
        for v in ("vulkan", "cpu", "rocm"):
            self.assertIn(v, x64)
        self.assertTrue(any(k.startswith("cuda") for k in x64))
        self.assertIn("vulkan", backend.ALL_VARIANTS["linux-arm64"])
        with mock.patch.object(sys, "platform", "linux"), mock.patch("platform.machine", return_value="x86_64"):
            self.assertEqual(backend.platform_key(), "linux-x64")
        with mock.patch.object(sys, "platform", "linux"), mock.patch("platform.machine", return_value="aarch64"):
            self.assertEqual(backend.platform_key(), "linux-arm64")

    def test_extract_tar_drops_top_folder(self):
        d = Path(tempfile.mkdtemp())
        arc = d / "llama.tar.gz"
        with tarfile.open(arc, "w:gz") as t:
            for name, data in (("llama-b1/llama-server", b"ELF"), ("llama-b1/libggml.so.1.3.0", b"lib")):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            link = tarfile.TarInfo("llama-b1/libggml.so.1")
            link.type, link.linkname = tarfile.SYMTYPE, "libggml.so.1.3.0"
            t.addfile(link)
        out = d / "out"
        backend.extract(arc, out)
        self.assertEqual((out / "llama-server").read_bytes(), b"ELF")
        self.assertTrue((out / "libggml.so.1.3.0").exists())

    def test_extract_refuses_escape(self):
        d = Path(tempfile.mkdtemp())
        arc = d / "bad.zip"
        with zipfile.ZipFile(arc, "w") as z:
            z.writestr("../evil.txt", "x")
        with self.assertRaises(Exception):
            backend.extract(arc, d / "out")
        self.assertFalse((d / "evil.txt").exists())

    def test_extract_zip_top_folder(self):
        d = Path(tempfile.mkdtemp())
        arc = d / "w.zip"
        with zipfile.ZipFile(arc, "w") as z:
            z.writestr("llama-b1/llama-server.exe", "MZ")
        backend.extract(arc, d / "out")
        self.assertTrue((d / "out" / "llama-server.exe").exists())


class LinuxGpus(unittest.TestCase):
    def test_gfx_names(self):
        self.assertEqual(hardware.gfx_name(110501), "gfx1151")
        self.assertEqual(hardware.gfx_name(90010), "gfx90a")
        self.assertEqual(hardware.gfx_name(110000), "gfx1100")

    def test_strix_halo_igpu_from_sysfs(self):
        root = Path(tempfile.mkdtemp())
        dev = root / "class" / "drm" / "card1" / "device"
        for f, v in (("class", "0x030000"), ("vendor", "0x1002"), ("device", "0x1586"),
                     ("mem_info_vram_total", str(512 * 2 ** 20)), ("mem_info_gtt_total", str(96 * GB)),
                     ("mem_info_vram_used", str(100 * 2 ** 20))):
            _w(dev / f, v)
        gpus = hardware.linux_gpus(str(root))
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g.vendor, "amd")
        self.assertTrue(g.integrated)
        self.assertEqual(g.gtt, 96 * GB)

    def test_llama_devices_join_the_probed_gpu(self):
        # one PCI id names three models; llama.cpp (Vulkan) reports the one that is fitted, plus VRAM + GTT as memory
        def halo():
            return GPU("AMD Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics", "amd", 96 * GB, 96 * GB,
                       96 * GB, True, gtt=24 * GB, arch="gfx1151", pci="0000:c4:00.0")
        dev = {"name": "Vulkan0", "desc": "AMD Radeon 8060S Graphics (RADV STRIX_HALO)", "total_mib": 121826, "free_mib": 120151}
        out = hardware._merge_backend([halo()], [dev])
        self.assertEqual(len(out), 1)
        g = out[0]
        self.assertEqual((g.device, g.arch, g.vram_total, g.integrated), ("Vulkan0", "gfx1151", 96 * GB, True))
        hw = hardware._finish(hardware.Hardware(ram_total=32 * GB, gpus=[halo()]), [dev])
        self.assertEqual(hw.gpus[0].vram_total, 96 * GB)   # what ROCm sees, not Vulkan's VRAM + GTT
        self.assertTrue(hardware.vendor_report(hw)[0]["arch"])
        # names that share nothing still join when it is the only card of that vendor
        odd = hardware._merge_backend([GPU("AMD GPU (0x1586)", "amd", 96 * GB, 96 * GB, 96 * GB, arch="gfx1151")], [dev])
        self.assertEqual((len(odd), odd[0].arch), (1, "gfx1151"))
        # two cards of one vendor are never guessed at
        two = hardware._merge_backend([GPU("AMD GPU (0x1)", "amd", 8 * GB, 8 * GB, 8 * GB, arch="gfx1100"),
                                       GPU("AMD GPU (0x2)", "amd", 8 * GB, 8 * GB, 8 * GB, arch="gfx1200")], [dev])
        self.assertEqual([g.arch for g in two], [""])
        nv = hardware._merge_backend([GPU("NVIDIA GeForce RTX 4090", "nvidia", 24 * GB, 24 * GB, 24 * GB)],
                                     [{"name": "CUDA0", "desc": "NVIDIA GeForce RTX 4090", "total_mib": 24564, "free_mib": 23000}])
        self.assertEqual((nv[0].device, nv[0].vram_total), ("CUDA0", 24564 * 2 ** 20))

    def test_kfd_topology(self):
        root = Path(tempfile.mkdtemp())
        node = root / "class" / "kfd" / "kfd" / "topology" / "nodes" / "1" / "properties"
        _w(node, "simd_count 80\ngfx_target_version 110501\nlocation_id 50432\ndomain 0\n")
        self.assertEqual(hardware._kfd_targets(str(root)), {"0000:c5:00.0": "gfx1151"})

    def test_vllm_on_linux_amd(self):
        hw = hardware.Hardware(gpus=[GPU("AMD Radeon RX 7900 XTX", "amd", 24 * GB, 24 * GB, 24 * GB, arch="gfx1100")])
        with mock.patch.object(sys, "platform", "linux"):
            r = hardware.vendor_report(hw)[0]
        self.assertTrue(r["vllm_ok"])
        with mock.patch.object(sys, "platform", "win32"):
            r = hardware.vendor_report(hw)[0]
        self.assertFalse(r["vllm_ok"])


class VllmSetup(unittest.TestCase):
    def test_pip_args(self):
        self.assertEqual(vllm_engine.pip_args("cuda13", "0.35.0")[:2], ["vllm==0.35.0", "--torch-backend=auto"])
        a12 = vllm_engine.pip_args("cuda12", "0.35.0")
        self.assertIn(f"vllm=={vllm_engine.CUDA12_VLLM}", a12)
        self.assertIn("--torch-backend=cu129", a12)
        self.assertIn("https://wheels.vllm.ai/rocm/", vllm_engine.pip_args("rocm", "0.35.0"))
        self.assertIn("unsafe-best-match", vllm_engine.pip_args("xpu", "0.35.0"))

    def test_nightly_builds(self):
        self.assertEqual(vllm_engine.pip_args("rocm", "0.36.0rc1.dev9+gabc.rocm101", nightly_index="https://x/rocm101/"),
                         ["vllm==0.36.0rc1.dev9+gabc.rocm101", "--extra-index-url", "https://x/rocm101/"])
        self.assertIn("--torch-backend=auto", vllm_engine.pip_args("cuda13", "0.36.0rc1.dev9", nightly_index="https://x"))
        self.assertGreater(vllm_engine._version_key("0.36.0rc1.dev409+g9192bb291.rocm101"), vllm_engine._version_key("0.35.0"))
        self.assertGreater(vllm_engine._version_key("0.36.0rc1.dev425"), vllm_engine._version_key("0.36.0rc1.dev409+g1"))
        pages = {
            "https://wheels.vllm.ai/rocm/nightly/": '<a href="rocm101/">rocm101/</a><a href="rocm723/">rocm723/</a>',
            "https://wheels.vllm.ai/rocm/nightly/rocm101/vllm/":
                '<a href="x">vllm-0.36.0rc1.dev409%2Bg9192bb291.rocm101-cp314-cp314-manylinux_2_34_x86_64.whl</a>'
                '<a href="x">vllm-0.36.0rc1.dev400%2Bg1111111.rocm101-cp314-cp314-manylinux_2_34_x86_64.whl</a>',
            "https://wheels.vllm.ai/rocm/nightly/rocm723/vllm/":
                '<a href="x">vllm-0.37.0rc1.dev1%2Bg2222222.rocm723-cp312-cp312-manylinux_2_39_x86_64.whl</a>',   # another Python
            "https://wheels.vllm.ai/nightly/vllm/":
                '<a href="x">vllm-0.36.0rc1.dev425+gf943c9472-cp311-abi3-manylinux_2_28_x86_64.whl</a>',
        }
        with mock.patch.object(vllm_engine.net, "open_url", lambda url, **kw: io.BytesIO(pages[url].encode())):
            self.assertEqual(vllm_engine.nightly("rocm"), ("https://wheels.vllm.ai/rocm/nightly/rocm101/",
                                                           "0.36.0rc1.dev409+g9192bb291.rocm101"))
            self.assertEqual(vllm_engine.nightly("cuda13"), ("https://wheels.vllm.ai/nightly", "0.36.0rc1.dev425+gf943c9472"))
        with self.assertRaises(RuntimeError):
            vllm_engine.nightly("xpu")

    def test_uv_refuses_a_wheel_pip_takes(self):
        log = ("error: Failed to install: rocm_sdk_core-10.1.0-py3-none-linux_x86_64.whl (rocm-sdk-core==10.1.0)\n"
               "  Caused by: Invalid entry point name: amdclang++")
        self.assertEqual(vllm_engine.uv_refused_wheel(log), "rocm-sdk-core==10.1.0")
        self.assertIsNone(vllm_engine.uv_refused_wheel("error: Failed to download torch (torch==2.13.0): connection reset"))
        self.assertEqual(vllm_engine._index_args(["vllm", "--extra-index-url", "https://wheels.vllm.ai/rocm/", "--torch-backend=auto"]),
                         ["--extra-index-url", "https://wheels.vllm.ai/rocm/"])

    def test_a_model_newer_than_vllm(self):
        from talos import runtime
        e = runtime.Engine()
        e.launcher = "managed"
        e.logs.append("pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig")
        e.logs.append("  Value error, The checkpoint you are trying to load has model type `qwen4_moe` but Transformers "
                      "does not recognize this architecture.")
        with mock.patch.object(vllm_engine, "managed_status", lambda *a: {"version": "0.35.0", "target": "rocm"}):
            msg = e._vllm_failure(1)
        self.assertIn("vLLM 0.35.0 is older than this model", msg)
        self.assertIn("talos-cli vllm setup --nightly", msg)
        with mock.patch.object(vllm_engine, "managed_status", lambda *a: {"version": "0.36.0rc1", "target": "rocm", "channel": "nightly"}):
            self.assertNotIn("--nightly", e._vllm_failure(1))

    def test_ngram_table_is_placed(self):
        text = {"num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "hidden_size": 2048, "max_position_embeddings": 1048576, "num_experts": 256, "ngram_size": 3,
                "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000, "ple_embed_dim": 2048, "ple_layer_ids": [2]}
        bf16 = {"model_type": "qwen4_moe", "text_config": text}
        fp8 = dict(bf16, quantization_config={"quant_method": "fp8"})
        self.assertEqual(vllm_engine.ngram_table_bytes(text, bf16), 40_960_000_000)
        self.assertEqual(vllm_engine.ngram_table_bytes(text, fp8), 20_480_000_000)
        self.assertEqual(vllm_engine.ngram_table_bytes({"num_hidden_layers": 24}), 0)

        def plan(cfg, weights, gpu, ram):
            hw = hardware.Hardware(ram_total=ram, gpus=[gpu])
            with mock.patch.object(vllm_engine.hardware, "probe", lambda *a, **k: hw), \
                 mock.patch.object(vllm_engine.hub, "repo_tree", lambda r: [{"path": "model.safetensors", "size": weights}]), \
                 mock.patch.object(vllm_engine, "_repo_config_file", lambda r: cfg), \
                 mock.patch.object(vllm_engine, "remote_code", lambda r, w=None: "tokenizer"), \
                 mock.patch.object(vllm_engine, "managed_status", lambda *a: None), \
                 mock.patch.object(sys, "platform", "linux"):
                return vllm_engine.plan("org/model", 16384, 2)

        halo = GPU("AMD Radeon 8060S Graphics", "amd", 96 * GB, 96 * GB, 96 * GB, True, arch="gfx1151")
        big = GPU("NVIDIA H200", "nvidia", 141 * GB, 141 * GB, 141 * GB, arch="9.0")
        # a 96 GB GPU sharing a 128 GB machine: the FP8 model goes on the GPU whole, RAM is too small to pin its table
        p = plan(fp8, 60 * GB, halo, 31 * GB)
        self.assertEqual((p["ok"], p["table_on"], p["cpu_offload_gb"]), (True, "gpu", 0))
        args = vllm_engine.serve_args(p, "127.0.0.1", 9000, "m")
        self.assertEqual(args[args.index("--engram-config") + 1], '{"cpu_offload":false}')
        # its thinking and tool calls are split from the answer, and it runs fewer requests at once than vLLM's 1024
        self.assertEqual(args[args.index("--reasoning-parser") + 1], "qwen4")
        self.assertEqual(args[args.index("--tool-call-parser") + 1], "qwen4")
        self.assertEqual(vllm_engine._keeps_state({"layer_types": ["linear_attention", "full_attention"]}), True)
        hybrid = dict(fp8, text_config=dict(text, layer_types=["linear_attention", "full_attention"]))
        self.assertEqual(plan(hybrid, 60 * GB, halo, 31 * GB)["max_seqs"], 64)
        self.assertNotIn("--max-num-seqs", args)
        # BF16 fits neither way there: said plainly, with the FP8 build as the way out, and nothing "offloaded"
        p = plan(bf16, 113 * GB, halo, 31 * GB)
        self.assertEqual((p["ok"], p["table_on"]), (False, ""))
        self.assertIn("-FP8", p["why"])
        self.assertIn("Trust remote code", p["problems"][0])     # its tokenizer is code in the repo: said up front
        # a GPU server with RAM to spare: vLLM's own default (the table pinned in RAM), no extra flag
        with mock.patch.object(hardware, "nvidia_cuda_version", lambda: 13.0):
            p = plan(bf16, 113 * GB, big, 512 * GB)
        self.assertEqual((p["ok"], p["table_on"], p["cpu_offload_gb"]), (True, "ram", 0))
        self.assertNotIn("--engram-config", vllm_engine.serve_args(p, "127.0.0.1", 9000, "m"))

    @unittest.skipIf(os.name == "nt", "a link inside a Linux install")
    def test_rocm_counts_gpus_with_its_own_library(self):
        home = Path(tempfile.mkdtemp())
        lib = home / "vllm" / "venv" / "lib" / "python3.14" / "site-packages" / "_rocm_sdk_core" / "lib"
        _w(lib / "libamd_smi.so.27", "")
        _w(lib / "libamd_smi.so.27.1.0", "")
        with mock.patch.object(vllm_engine.paths, "app_dir", lambda: home), mock.patch.object(sys, "platform", "linux"):
            place = vllm_engine.Place()
            env = vllm_engine.target_env(place, "rocm")
            link = Path(env["AMDSMI_LIB_OVERRIDE"])
            # PyTorch redirects any load named libamd_smi.so* to a system copy: the link must not be named that
            self.assertFalse(link.name.startswith("libamd_smi.so"))
            self.assertEqual(os.readlink(link), str(lib / "libamd_smi.so.27"))
            self.assertEqual(vllm_engine.target_env(place, "rocm"), env)       # again: the same link
            self.assertIsNone(vllm_engine.target_env(place, "cuda13"))
        with mock.patch.object(vllm_engine.paths, "app_dir", lambda: Path(tempfile.mkdtemp())), \
             mock.patch.object(sys, "platform", "linux"):
            self.assertIsNone(vllm_engine.target_env(vllm_engine.Place(), "rocm"))   # a build without the wheel

    def test_code_in_the_repo_needs_a_yes(self):
        files = {"tokenizer_config.json": {"tokenizer_class": "Qwen4Tokenizer",
                                           "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}}
        def fake(url, **kw):
            name = url.rsplit("/", 1)[-1]
            if name not in files:
                raise OSError("404")
            return io.BytesIO(json.dumps(files[name]).encode())
        with mock.patch.object(vllm_engine.net, "open_url", fake):
            self.assertEqual(vllm_engine.remote_code("Qwen/Qwen4-35B-A3B-FP8", {}), "tokenizer")
            self.assertEqual(vllm_engine.remote_code("a/b", {"auto_map": {"AutoModelForCausalLM": "m.M"}}), "tokenizer and model")
            files.clear()
            self.assertEqual(vllm_engine.remote_code("a/b", {}), "")
        msg = vllm_engine.remote_code_message("Qwen/Qwen4-35B-A3B-FP8", "tokenizer")
        self.assertIn("If you trust Qwen", msg)
        from talos import runtime
        e = runtime.Engine()
        e.model = {"repo": "Qwen/Qwen4-35B-A3B-FP8"}
        e.logs.append("ValueError: Couldn't instantiate the backend tokenizer from one of:")
        self.assertIn("Trust remote code", e._vllm_failure(1))

    def test_pick_target(self):
        self.assertEqual(vllm_engine.pick_target([{"vendor": "nvidia", "vllm_ok": True, "vllm_cuda": 13, "vram_gb": 24}]), "cuda13")
        self.assertEqual(vllm_engine.pick_target([{"vendor": "nvidia", "vllm_ok": True, "vllm_cuda": 12, "vram_gb": 24}]), "cuda12")
        self.assertEqual(vllm_engine.pick_target([{"vendor": "amd", "vllm_ok": True, "vram_gb": 96}]), "rocm")
        self.assertIsNone(vllm_engine.pick_target([{"vendor": "amd", "vllm_ok": False}]))

    def test_secrets_never_on_the_command_line(self):
        p = {"ctx": 8192, "users": 4, "tp": 2, "experts": 64, "cpu_offload_gb": 0}
        env = {"HF_TOKEN": "hf_secret_123", "VLLM_API_KEY": "key_secret_456"}
        with mock.patch.object(vllm_engine.Place, "__init__", lambda s: (setattr(s, "wsl", True), setattr(s, "distro", "Ubuntu"),
                                                                           setattr(s, "_home", "/home/u"))[0]):
            cmd = vllm_engine.build_command("managed", "org/model", 8100, p, env)
        joined = " ".join(cmd)
        self.assertNotIn("hf_secret_123", joined)
        self.assertNotIn("key_secret_456", joined)
        self.assertIn("serve", cmd)
        self.assertIn("--enable-expert-parallel", cmd)
        self.assertIn("127.0.0.1", cmd)
        dk = vllm_engine.build_command("docker", "org/model", 8100, dict(p, gpu_vendor="amd"), env)
        self.assertNotIn("hf_secret_123", " ".join(dk))
        self.assertIn("/dev/kfd", dk)
        self.assertIn("vllm/vllm-openai-rocm:latest", dk)

    def test_wslenv_passes_names_only(self):
        env = vllm_engine.run_env("wsl", {"HF_TOKEN": "hf_x", "VLLM_API_KEY": "k"}, {})
        self.assertIn("HF_TOKEN/u", env["WSLENV"])
        self.assertIn("VLLM_API_KEY/u", env["WSLENV"])
        self.assertNotIn("hf_x", env["WSLENV"])

    def test_missing_library_hint(self):
        from talos import runtime
        kind, lib = runtime.diagnose(["llama-server: error while loading shared libraries: libgomp.so.1: cannot open "
                                      "shared object file: No such file or directory"], 127, False)
        self.assertEqual((kind, lib), ("syslib", "libgomp.so.1"))
        self.assertEqual(backend.install_hint([lib], "debian"), "sudo apt install libgomp1")
        self.assertEqual(backend.install_hint([lib], "arch"), "sudo pacman -S --needed gcc-libs")
        self.assertEqual(backend.install_hint([lib], "fedora"), "sudo dnf install libgomp")
        self.assertTrue(backend.GPU_RUNTIME_LIB.match("libamdhip64.so.6"))
        self.assertFalse(backend.GPU_RUNTIME_LIB.match("libgomp.so.1"))
        d = Path(tempfile.mkdtemp())
        _w(d / "os-release", 'NAME="CachyOS"\nID=cachyos\nID_LIKE=arch\n')
        self.assertEqual(backend.distro_family(str(d / "os-release")), "arch")
        m = backend.MISSING_LIB.search("Failed to import from vllm._C: ImportError('libnuma.so.1: cannot open shared "
                                       "object file: No such file or directory')")
        self.assertEqual(m.group(1), "libnuma.so.1")
        self.assertEqual(backend.install_hint(["libnuma.so.1"], "fedora"), "sudo dnf install numactl-libs")
        self.assertEqual(backend.distro_family(text="ID=ubuntu\nID_LIKE=debian\n"), "debian")

    def test_trained_context(self):
        self.assertEqual(vllm_engine.trained_context({"max_position_embeddings": 8192}), 8192)
        self.assertEqual(vllm_engine.trained_context({"max_position_embeddings": 32768, "rope_scaling":
                         {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}), 131072)
        self.assertEqual(vllm_engine.trained_context({"max_position_embeddings": 131072, "rope_scaling":
                         {"rope_type": "llama3", "factor": 8.0}}), 131072)
        self.assertEqual(vllm_engine.trained_context({}), 0)

    def test_vllm_batches_by_default(self):
        args = vllm_engine.serve_args({"ctx": 8192, "users": 1, "cpu": True}, "127.0.0.1", 9000, "m")
        self.assertNotIn("--max-num-seqs", args)
        config.update({"vllm_max_seqs": 16})
        try:
            args = vllm_engine.serve_args({"ctx": 8192, "users": 1, "cpu": True}, "127.0.0.1", 9000, "m")
            self.assertEqual(args[args.index("--max-num-seqs") + 1], "16")
        finally:
            config.update({"vllm_max_seqs": 0})

    def test_phases(self):
        self.assertEqual(vllm_engine.phase_of("INFO Capturing CUDA graphs (mixed prefill-decode)"), "capturing GPU graphs")
        self.assertEqual(vllm_engine.phase_of("INFO:     Application startup complete."), "starting the server")


class NamedUsers(unittest.TestCase):
    def setUp(self):
        config.update({"server_users": []})
        apilog.clear()

    def test_key_names_the_user(self):
        rec, key = apilog.create_user("Sam's laptop")
        self.assertTrue(key.startswith("tk-"))
        self.assertNotIn("hash", rec)
        stored = config.get("server_users")[0]
        self.assertNotIn(key, json.dumps(stored))          # only a fingerprint is kept
        self.assertEqual(apilog.user_for({"Authorization": f"Bearer {key}"})["name"], "Sam's laptop")
        self.assertIsNone(apilog.user_for({"Authorization": "Bearer tk-wrong"}))
        apilog.set_user(rec["id"], enabled=False)
        self.assertIsNone(apilog.user_for({"Authorization": f"Bearer {key}"}))
        with self.assertRaises(ValueError):
            apilog.create_user("sam's LAPTOP")
        apilog.set_user(rec["id"], delete=True)
        self.assertEqual(apilog.list_users(), [])

    def test_settings_never_show_user_hashes(self):
        apilog.create_user("Ada")
        self.assertNotIn("server_users", config.public_view())

    def test_live_requests_and_totals(self):
        rec, key = apilog.create_user("Ada")
        h = SimpleNamespace(headers={"Authorization": f"Bearer {key}", "User-Agent": "OpenAI/Python 1.2"},
                            client_address=("10.0.0.5", 5000), path="/v1/chat/completions", command="POST")
        e = apilog.begin(h, "local server :1234")
        apilog.note_size(e, 4000)
        apilog.progress(e, 1)
        apilog.progress(e, 5)
        act = apilog.active()
        self.assertEqual(len(act), 1)
        self.assertEqual(act[0]["user"], "Ada")
        self.assertEqual(act[0]["live_tokens"], 6)
        self.assertEqual(act[0]["est_prompt_tokens"], 1000)
        self.assertNotIn("_key", act[0])
        e["status"] = 200
        apilog.end(e, e["t"])
        self.assertEqual(apilog.active(), [])
        people = apilog.clients()
        self.assertEqual(people[0]["user"], "Ada")
        self.assertEqual(people[0]["tokens"], 6)
        self.assertIn("10.0.0.5", people[0]["addresses"])


class Monitor(unittest.TestCase):
    def _engine(self, state="ready"):
        return SimpleNamespace(state=state, upstream=None, backend_key=None, kind="llamacpp", proc=None,
                               status=lambda: {"state": state, "model": {"name": "m"}, "stats": {"tok_s": 12.5},
                                               "progress": 0.4, "phase": "reading model", "plan": None, "buffers": {}})

    def test_waybar(self):
        apilog.clear()
        w = monitor.waybar(self._engine())
        self.assertEqual(w["class"], "ready")
        self.assertIn("12.5 tok/s", w["text"])
        self.assertIn("loading 40%", monitor.waybar(self._engine("loading"))["text"])

    def test_users_view(self):
        apilog.clear()
        config.update({"server_users": []})
        rec, _ = apilog.create_user("Bo")
        u = monitor.users(self._engine())
        self.assertTrue(any(p.get("user_id") == rec["id"] and not p["online"] for p in u["people"]))

    def test_buffer_devices(self):
        self.assertEqual(monitor._device_of("model:CPU_Mapped"), "ram")
        self.assertEqual(monitor._device_of("KV:CUDA_Host"), "ram")
        self.assertEqual(monitor._device_of("KV:Vulkan0"), "gpu:Vulkan0")

    def test_prometheus(self):
        m = monitor._prom('# HELP x\nvllm:num_requests_running{model_name="a"} 2\nvllm:num_requests_waiting 1.0\n')
        self.assertEqual(m["vllm:num_requests_running"], 2)
        self.assertEqual(m["vllm:num_requests_waiting"], 1)


class Hyprland(unittest.TestCase):
    def test_snippet_syntax_by_version(self):
        new = linuxdesk.hypr_snippet("v0.54.1", "chromium-127.0.0.1__-Default")
        self.assertIn("windowrule = opacity 0.97 0.92, match:class ^(chromium\\-127\\.0\\.0\\.1__\\-Default)$", new)
        self.assertIn("bind = SUPER, T, exec, talos", new)
        old = linuxdesk.hypr_snippet("v0.48.0")
        self.assertIn("windowrulev2 = opacity", old)
        self.assertNotIn("match:class", old)

    def test_files_written_not_user_configs(self):
        home = Path(tempfile.mkdtemp())
        _w(home / "hypr" / "hyprland.conf", "# mine\n")
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(home)}), mock.patch.object(linuxdesk, "hyprland", return_value=None):
            out = linuxdesk.install_snippets()
        self.assertEqual((home / "hypr" / "hyprland.conf").read_text(), "# mine\n")
        self.assertTrue((home / "hypr" / "talos.conf").exists())
        self.assertEqual(json.loads("\n".join(l for l in (home / "waybar" / "talos.jsonc").read_text().splitlines()
                                              if not l.startswith("//")))["custom/talos"]["exec"], "talos-cli waybar --follow")
        self.assertTrue(any("source =" in line for _, line in out["add"]))


class LinuxPackage(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(build_wheel.pep440("0.2.5"), "0.2.5")
        self.assertEqual(build_wheel.pep440("0.2.5-dev.8"), "0.2.5.dev8")

    def test_wheel(self):
        out = Path(tempfile.mkdtemp())
        whl = build_wheel.build(out)
        self.assertRegex(whl.name, update.WHEEL_RE)
        with zipfile.ZipFile(whl) as z:
            names = z.namelist()
            self.assertIn("talos/web/index.html", names)
            self.assertIn("talos/cli.py", names)
            self.assertFalse(any("__pycache__" in n for n in names))
            meta = z.read(next(n for n in names if n.endswith("/METADATA"))).decode()
            self.assertIn("Requires-Dist: rich>=14", meta)

    def test_linux_update_helper(self):
        root = Path(tempfile.mkdtemp())
        for p in ("bin/uv", "venv/bin/python"):
            _w(root / p, "")
        started = {}

        def fake_popen(cmd, **kw):
            started["cmd"] = cmd
            (update.updates_dir() / "apply-update.started").write_text("1")
            return SimpleNamespace()
        with mock.patch.object(update.paths, "linux_install", return_value={"root": str(root)}), \
                mock.patch.object(update.subprocess, "Popen", fake_popen), \
                mock.patch.object(sys, "argv", [str(root / "venv/bin/talos")]):
            script = update.install_linux(Path("/tmp/talos-0.2.5-py3-none-any.whl"), wait_pid=4242)
        text = script.read_text()
        self.assertEqual(started["cmd"][0], "sh")
        self.assertIn("kill -0 4242", text)
        self.assertIn("--reinstall-package talos", text)
        self.assertIn(str(root / "venv" / "bin" / "talos"), text.splitlines()[-1])   # starts the window again
        self.assertRegex(text, r"python'? -I -c ")          # records the version without importing from the cwd

    def test_install_sh_python_is_isolated(self):
        # run from a Talos checkout, plain `python -c "import talos"` would load the checkout, not the install
        sh = (Path(__file__).resolve().parents[1] / "installer" / "linux" / "install.sh").read_text(encoding="utf-8")
        calls = re.findall(r'(?<!--python )"\$PY" +(-[^\s)]+)', sh)      # "$PY" run as a program
        self.assertEqual(calls.count("-I"), 3)
        self.assertEqual([c for c in calls if c not in ("-I", "--version")], [])


if __name__ == "__main__":
    unittest.main()
