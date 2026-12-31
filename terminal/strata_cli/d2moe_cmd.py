"""`strata d2moe` — native D2MoE (`upfirst` dynamic neuron MoE) CLI commands.

Adds first-class support for D2MoE packed models (INT8 active FFN + packed INT4 residual fill +
rank-64 `upfirst` dynamic routers) with O_DIRECT NVMe/RAM streaming on consumer GPUs (8 GB+ VRAM).

Subcommands:
  - `strata d2moe pull <repo_id>`   Download a D2MoE model pack from Hugging Face (resumable)
  - `strata d2moe serve <target>`   Start OpenAI-compatible SSE server (local dir or HF repo ID)
  - `strata d2moe chat`             Interactive streaming terminal chat client
  - `strata d2moe info <pack_dir>`  Inspect pack metadata, layers, routers, and memory requirements
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "kotl1nML/Muse-Glimmer-1.5-30B-Uncensored-D2MoE"


def default_d2moe_root() -> Path:
    env = os.environ.get("STRATA_D2MOE_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "strata" / "models" / "d2moe"


def is_hf_repo_id(target: str) -> bool:
    if os.path.exists(target) or target.startswith((".", "/", "~")):
        return False
    return bool(re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", target))


def repo_id_to_dir(repo_id: str, root: Path | None = None) -> Path:
    slug = repo_id.replace("/", "--")
    return (root or default_d2moe_root()) / slug


def is_d2moe_pack_dir(path: str | Path) -> bool:
    p = Path(path).expanduser()
    return p.is_dir() and (p / "pack_index.json").is_file()


def inspect_pack(pack_dir: str | Path) -> dict[str, Any]:
    p = Path(pack_dir).expanduser().resolve()
    idx_path = p / "pack_index.json"
    if not idx_path.is_file():
        raise ValueError(f"not a D2MoE pack (missing pack_index.json): {p}")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    n_layers = int(idx.get("layers", 0))
    ffn_dir = p / "ffn"
    present_layers = 0
    has_i4_fill = True
    for li in range(n_layers):
        ldir = ffn_dir / f"L{li:02d}"
        if (ldir / "up.i8").is_file() and (ldir / "gate.i8").is_file() and (ldir / "down_t.i8").is_file():
            present_layers += 1
        if not (ldir / "down_t.i4").is_file():
            has_i4_fill = False

    routers_candidates = sorted(p.glob("routers*.pt"))
    routers_path = str(routers_candidates[0]) if routers_candidates else None
    total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return {
        "pack_dir": str(p),
        "arch": idx.get("arch", "unknown"),
        "layers": n_layers,
        "layers_present": present_layers,
        "complete": present_layers == n_layers and routers_path is not None,
        "hidden_size": int(idx.get("H", 0)),
        "intermediate_size": int(idx.get("N", 0)),
        "has_int4_fill": bool(has_i4_fill and present_layers == n_layers),
        "routers": routers_path,
        "disk_gb": round(total_bytes / 1e9, 2),
        "min_vram_gb": 8,
        "recommended_ram_gb": 16,
    }


def add_parser(sp: argparse._SubParsersAction) -> None:
    d2 = sp.add_parser(
        "d2moe",
        help="run D2MoE (upfirst dynamic neuron MoE) models with NVMe/RAM streaming",
    )
    d2_sp = d2.add_subparsers(dest="d2moe_command", required=True)

    pull = d2_sp.add_parser("pull", help="download a D2MoE pack from Hugging Face")
    pull.add_argument("repo_id", nargs="?", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    pull.add_argument("--dir", dest="dest_dir", default=None, help="destination folder (default: ~/.local/share/strata/models/d2moe/<slug>)")
    pull.add_argument("--revision", default="main", help="Hugging Face git revision")
    pull.add_argument("--workers", type=int, default=8, help="concurrent download workers")
    pull.add_argument("--output", choices=("human", "json"), default="human")

    srv = d2_sp.add_parser("serve", help="serve a D2MoE pack over OpenAI-compatible HTTP SSE")
    srv.add_argument("target", nargs="?", default=DEFAULT_HF_REPO, help=f"local D2MoE pack directory or HF repo ID (default: {DEFAULT_HF_REPO})")
    srv.add_argument("--routers", default=None, help="override path to routers_r64.pt")
    srv.add_argument("--active", type=float, default=0.50, help="active FFN neuron fraction (default: 0.50)")
    srv.add_argument("--cascade", type=float, default=0.25, help="upfirst cascade margin fraction (default: 0.25)")
    srv.add_argument("--beta", type=float, default=0.10, help="router variance penalty beta (default: 0.10)")
    srv.add_argument("--ctx", type=int, default=8000, help="KV cache context length (default: 8000)")
    srv.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    srv.add_argument("--ram-cache-gb", type=float, default=3.0, help="hot FFN RAM cache budget in GiB (default: 3.0)")
    srv.add_argument("--nvme-temp-limit", type=float, default=78.0, help="NVMe thermal throttle threshold in C (default: 78.0)")
    srv.add_argument("--no-fill4-ram", action="store_true", help="stream INT4 fill matrices instead of keeping in RAM")
    srv.add_argument("--pull", action="store_true", help="automatically pull from Hugging Face if target repo is not cached locally")
    srv.add_argument("--plan", action="store_true", help="validate target and print launch plan without loading weights")
    srv.add_argument("--output", choices=("human", "json"), default="human")

    chat = d2_sp.add_parser("chat", help="interactive streaming terminal chat against a running D2MoE/Strata server")
    chat.add_argument("--url", default=os.environ.get("STRATA_URL", "http://127.0.0.1:8080"), help="server base URL")
    chat.add_argument("--ctx", default=os.environ.get("STRATA_CTX", "8000"), help="context label shown in header")
    chat.add_argument("--temperature", type=float, default=0.6)
    chat.add_argument("--top-p", type=float, default=0.95)
    chat.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))

    info = d2_sp.add_parser("info", help="inspect a local D2MoE model pack")
    info.add_argument("pack_dir", help="path to local D2MoE pack directory")
    info.add_argument("--output", choices=("human", "json"), default="human")


def _pull_hf(repo_id: str, dest_dir: Path, revision: str = "main", workers: int = 8) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ValueError(
            "huggingface_hub is required to pull D2MoE packs from Hugging Face. "
            "Install it with: pip install huggingface_hub"
        ) from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=str(dest_dir),
        max_workers=int(workers),
        token=token,
    )
    return dest_dir


def _run_chat(url: str, ctx_label: str, temperature: float, top_p: float, api_key: str) -> int:
    bold, dim, cyan, green, yellow, red, reset = (
        "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"
    )
    base_url = url.rstrip("/")

    def _get_model() -> str | None:
        try:
            req = urllib.request.Request(f"{base_url}/v1/models")
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.load(resp)
            items = data.get("data") or []
            return items[0].get("id", "d2moe") if items else None
        except Exception:
            return None

    print(f"{bold}{cyan}=== Strata D2MoE Terminal Chat (ctx={ctx_label}) ==={reset}")
    print(f"{dim}Endpoint: {base_url}{reset}")
    model = _get_model()
    if not model:
        print(f"{yellow}Waiting for D2MoE server...{reset}", end="", flush=True)
        while not model:
            time.sleep(2)
            print(".", end="", flush=True)
            model = _get_model()
        print(f"\n{green}Connected!{reset}")
    print(f"{bold}Model:{reset} {green}{model}{reset}")
    print(f"{dim}Commands: /clear | /quit{reset}\n")

    messages: list[dict[str, str]] = []
    while True:
        try:
            user_input = input(f"{bold}{cyan}You   > {reset}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not user_input:
            continue
        if user_input in ("/quit", "/exit", "exit"):
            return 0
        if user_input == "/clear":
            messages.clear()
            print(f"{dim}History cleared.{reset}\n")
            continue

        messages.append({"role": "user", "content": user_input})
        print(f"{bold}{green}Model > {reset}", end="", flush=True)
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        t_first = None
        chunks = 0
        reasoning_open = False
        reply_parts: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("error"):
                        print(f"\n{red}Server error: {ev['error']}{reset}", flush=True)
                        break
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if rc:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if not reasoning_open:
                            print(f"{dim}[think] ", end="", flush=True)
                            reasoning_open = True
                        print(rc, end="", flush=True)
                        chunks += 1
                    content = delta.get("content")
                    if content:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if reasoning_open:
                            print(f"\n{reset}{bold}{green}Model > {reset}", end="", flush=True)
                            reasoning_open = False
                        print(content, end="", flush=True)
                        reply_parts.append(content)
                        chunks += 1
            if reasoning_open:
                print(reset)
            dt = time.perf_counter() - t0
            gen_dt = (time.perf_counter() - t_first) if t_first else dt
            tps = chunks / max(gen_dt, 1e-3)
            ttft = (t_first - t0) if t_first else 0.0
            print(f"\n{dim}[{chunks} chunks | TTFT {ttft:.1f}s | ~{tps:.1f} tok/s | {dt:.1f}s]{reset}\n")
            messages.append({"role": "assistant", "content": "".join(reply_parts)})
        except urllib.error.HTTPError as e:
            print(f"\n{red}HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:400]}{reset}\n")
            messages.pop()
        except Exception as e:
            print(f"\n{red}Error: {e}{reset}\n")
            messages.pop()


def run(a: argparse.Namespace) -> int:
    cmd = a.d2moe_command
    if cmd == "info":
        info = inspect_pack(a.pack_dir)
        if a.output == "json":
            print(json.dumps(info, indent=2))
        else:
            print(f"D2MoE Pack: {info['pack_dir']}")
            print(f"  arch:         {info['arch']} (L={info['layers']}, H={info['hidden_size']}, N={info['intermediate_size']})")
            print(f"  layers ready: {info['layers_present']}/{info['layers']} | INT4 fill: {info['has_int4_fill']} | complete: {info['complete']}")
            print(f"  routers:      {info['routers'] or 'MISSING'}")
            print(f"  disk size:    {info['disk_gb']:.2f} GB | min VRAM: {info['min_vram_gb']} GB | rec RAM: {info['recommended_ram_gb']} GB")
        return 0 if info["complete"] else 1

    if cmd == "pull":
        dest = Path(a.dest_dir).expanduser() if a.dest_dir else repo_id_to_dir(a.repo_id)
        if a.output == "human":
            print(f"Pulling D2MoE pack {a.repo_id} -> {dest} ...")
        _pull_hf(a.repo_id, dest, revision=a.revision, workers=a.workers)
        info = inspect_pack(dest)
        if a.output == "json":
            print(json.dumps({"repo_id": a.repo_id, **info}, indent=2))
        else:
            print(f"Ready: {dest} ({info['disk_gb']:.2f} GB, complete={info['complete']})")
            print(f"Run:   strata d2moe serve {dest} --active 0.50 --ctx 8000 --port 8080")
        return 0

    if cmd == "chat":
        return _run_chat(a.url, str(a.ctx), a.temperature, a.top_p, a.api_key)

    if cmd == "serve":
        target = a.target
        if is_hf_repo_id(target):
            local_dir = repo_id_to_dir(target)
            if not is_d2moe_pack_dir(local_dir):
                if a.pull and not a.plan:
                    print(f"Pulling {target} -> {local_dir} ...", flush=True)
                    _pull_hf(target, local_dir)
                elif not a.plan:
                    raise ValueError(
                        f"D2MoE pack {target} is not cached at {local_dir}. "
                        f"Run `strata d2moe pull {target}` first or pass `--pull`."
                    )
            pack_path = local_dir
        else:
            pack_path = Path(target).expanduser().resolve()

        plan = {
            "engine": "d2moe_upfirst_streaming",
            "pack_dir": str(pack_path),
            "routers": a.routers or str(pack_path / "routers_r64.pt"),
            "active": a.active,
            "cascade": a.cascade,
            "beta": a.beta,
            "ctx": a.ctx,
            "host": a.host,
            "port": a.port,
            "ram_cache_gb": a.ram_cache_gb,
            "nvme_temp_limit": a.nvme_temp_limit,
            "keep_fill4_ram": not a.no_fill4_ram,
        }
        if is_d2moe_pack_dir(pack_path):
            plan["pack"] = inspect_pack(pack_path)
        if a.plan:
            if a.output == "json":
                print(json.dumps(plan, indent=2))
            else:
                print(f"D2MoE serve plan: {plan['pack_dir']}")
                print(f"  url=http://{a.host}:{a.port} ctx={a.ctx} active={a.active} cascade={a.cascade} ram_cache={a.ram_cache_gb}GB")
            return 0

        if not is_d2moe_pack_dir(pack_path):
            raise ValueError(f"not a valid D2MoE pack directory: {pack_path}")

        try:
            from serve.d2moe_engine import D2MoEStreamingEngine, serve as serve_d2moe
        except ImportError as exc:
            raise ValueError(
                f"D2MoE streaming runtime requires PyTorch, Triton, and Transformers ({exc}). "
                "Install with: pip install torch triton transformers numpy"
            ) from exc

        engine = D2MoEStreamingEngine(
            str(pack_path),
            routers_path=plan["routers"],
            active=a.active,
            cascade=a.cascade,
            beta=a.beta,
            ctx_len=a.ctx,
            keep_fill4_ram=not a.no_fill4_ram,
            ram_cache_gb=a.ram_cache_gb,
            nvme_temp_limit=a.nvme_temp_limit,
        )
        serve_d2moe(engine, host=a.host, port=a.port)
        return 0

    raise ValueError(f"unknown d2moe subcommand: {cmd}")
