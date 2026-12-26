import os
from pathlib import Path

# --- Все кэши и сохранения внутри папки программы ---
APP_DIR = Path(__file__).resolve().parent
CACHE_ROOT = APP_DIR / "cache"
HF_CACHE_DIR = CACHE_ROOT / "huggingface"
HF_HUB_CACHE_DIR = HF_CACHE_DIR / "hub"
TORCH_CACHE_DIR = CACHE_ROOT / "torch"
OLLAMA_MODELS_DIR = CACHE_ROOT / "ollama_models"
DEFAULT_EXPORT_DIR = APP_DIR / "rnd_exports"

for _d in (HF_CACHE_DIR, HF_HUB_CACHE_DIR, TORCH_CACHE_DIR, OLLAMA_MODELS_DIR, DEFAULT_EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Должно выполняться ДО импорта transformers / huggingface_hub
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE_DIR)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
os.environ.setdefault("OLLAMA_MODELS", str(OLLAMA_MODELS_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import csv
import gc
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


APP_NAME = "Recursive Neural Dynamics"

RECOMMENDED_MODELS = [
    ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B — гибрид Gated DeltaNet + Attn (CPU/тест)"),
    ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-2B — гибрид Gated DeltaNet + Attn"),
    ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B — гибрид Gated DeltaNet + Attn (оптимум 12–16 GB)"),
    ("Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B-Base — базовый чекпойнт без chat-шаблона"),
    ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B — гибрид Gated DeltaNet + Attn (24 GB)"),
    ("Qwen/Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B-Base — базовый чекпойнт 9B"),
    ("Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-27B — крупный гибрид DeltaNet"),
    ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B — целевая модель ТЗ (55.6 GB BF16 / ~18 GB 4-bit)"),
    ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B — целевой плотный Transformer"),
    ("ibm-granite/granite-4.0-h-1b", "ibm-granite/granite-4.0-h-1b — компактный Mamba-2 гибрид"),
    ("ibm-granite/granite-4.0-h-micro", "ibm-granite/granite-4.0-h-micro — плотный Mamba-2 гибрид 3B"),
    ("ibm-granite/granite-4.0-h-tiny", "ibm-granite/granite-4.0-h-tiny — MoE Mamba-2 (7B / 1B акт.)"),
    ("ibm-granite/granite-4.0-h-small", "ibm-granite/granite-4.0-h-small — MoE Mamba-2 NoPE (32B / 9B акт.)"),
    ("ai21labs/AI21-Jamba-Reasoning-3B", "ai21labs/AI21-Jamba-Reasoning-3B — Mamba + Attn (256K)"),
    ("Zyphra/Zamba2-2.7B", "Zyphra/Zamba2-2.7B — Mamba-2 + общие блоки внимания"),
    ("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "nvidia/NVIDIA-Nemotron-Nano-9B-v2 — Mamba-2 + 4 Attn (9B)"),
    ("ibm-ai-platform/Bamba-9B-v2", "ibm-ai-platform/Bamba-9B-v2 — Mamba-2 гибрид (9B)"),
    ("google/recurrentgemma-2b", "google/recurrentgemma-2b — рекуррентная модель 2B"),
    ("BlinkDL/rwkv7-g1", "BlinkDL/rwkv7-g1 — чистая RNN (выбор .pth внутри репозитория)"),
]


class DownloadCancelledError(RuntimeError):
    pass


class HFDownloadWorker(QThread):
    progress = Signal(int, float, float, str)  # percent, downloaded_gb, total_gb, speed_text
    status = Signal(str, str)
    completed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        repo_id: str,
        revision: str = "main",
        token: str = "",
        endpoint: str = "",
        disable_xet: bool = True,
        cache_dir: str = "",
    ):
        super().__init__()
        self.repo_id = repo_id
        self.revision = revision or "main"
        self.token = token or None
        self.endpoint = endpoint or None
        self.disable_xet = disable_xet
        self.cache_dir = cache_dir or str(HF_HUB_CACHE_DIR)
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        if self.disable_xet:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        else:
            os.environ.pop("HF_HUB_DISABLE_XET", None)

        if self.endpoint:
            os.environ["HF_ENDPOINT"] = self.endpoint

        try:
            import huggingface_hub.constants as hf_constants
            from huggingface_hub import HfApi, snapshot_download

            hf_constants.HF_HUB_DISABLE_XET = bool(self.disable_xet)

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self.status.emit("Получение метаданных репозитория…", "#eab308")
            api = HfApi(token=self.token, endpoint=self.endpoint)
            info = api.model_info(self.repo_id, revision=self.revision, files_metadata=True)
            total_bytes = sum(
                (sib.size or 0)
                for sib in (info.siblings or [])
                if sib.rfilename and not sib.rfilename.startswith(".")
            )

            lock = threading.Lock()
            state = {"bytes": 0, "t0": time.monotonic(), "last_emit": 0.0}
            worker = self

            class QtTqdmBridge:
                def __init__(self, *args, **kwargs):
                    self.total = kwargs.get("total") or 0
                    self.n = kwargs.get("initial") or 0
                    self._t0 = time.monotonic()
                    unit = kwargs.get("unit", "")
                    self._is_bytes = (unit in ("B", "iB")) or (self.total > 10_000)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                @property
                def format_dict(self):
                    dt = max(time.monotonic() - self._t0, 1e-6)
                    return {
                        "n": self.n,
                        "total": self.total,
                        "elapsed": dt,
                        "rate": self.n / dt if self.n > 0 else 0.0,
                    }

                def update(self, n=1):
                    if worker.cancel_event.is_set():
                        raise DownloadCancelledError("Загрузка отменена пользователем.")
                    if not n:
                        return
                    self.n += n
                    if not self._is_bytes:
                        return
                    with lock:
                        state["bytes"] += int(n)
                        now = time.monotonic()
                        if now - state["last_emit"] >= 0.15 or (
                            total_bytes > 0 and state["bytes"] >= total_bytes
                        ):
                            cur = state["bytes"]
                            dt = max(now - state["t0"], 1e-6)
                            speed_mb = (cur / (1024 ** 2)) / dt
                            pct = int(min(100, (cur / total_bytes) * 100)) if total_bytes > 0 else 0
                            worker.progress.emit(
                                pct,
                                cur / (1024 ** 3),
                                total_bytes / (1024 ** 3),
                                f"{speed_mb:.1f} MB/s",
                            )
                            state["last_emit"] = now

                def reset(self, total=None):
                    self.n = 0
                    self._t0 = time.monotonic()
                    if total is not None:
                        self.total = total

                def set_description(self, *args, **kwargs):
                    pass

                def set_description_str(self, *args, **kwargs):
                    pass

                def set_postfix(self, *args, **kwargs):
                    pass

                def set_postfix_str(self, *args, **kwargs):
                    pass

                def refresh(self, *args, **kwargs):
                    pass

                def display(self, *args, **kwargs):
                    pass

                def clear(self, *args, **kwargs):
                    pass

                def close(self):
                    pass

                @classmethod
                def write(cls, *args, **kwargs):
                    pass

                @classmethod
                def get_lock(cls):
                    return lock

                @classmethod
                def set_lock(cls, new_lock):
                    pass

            self.status.emit("Скачивание весов из Hugging Face…", "#38bdf8")
            local_path = snapshot_download(
                repo_id=self.repo_id,
                revision=self.revision,
                token=self.token,
                endpoint=self.endpoint,
                cache_dir=self.cache_dir,
                tqdm_class=QtTqdmBridge,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
            )
            final_total = max(total_bytes, state["bytes"])
            self.progress.emit(
                100,
                state["bytes"] / (1024 ** 3),
                final_total / (1024 ** 3),
                "Готово",
            )
            self.status.emit("Загрузка HF завершена", "#22c55e")
            self.completed.emit(local_path)
        except DownloadCancelledError as exc:
            self.status.emit("Загрузка отменена", "#f59e0b")
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class OllamaPullWorker(QThread):
    progress = Signal(int, float, float, str)  # percent, downloaded_gb, total_gb, status/speed
    status = Signal(str, str)
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, base_url: str, model_name: str):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name.strip()
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        if not self.model_name:
            self.failed.emit("Укажите имя модели Ollama (например, qwen3:4b).")
            return

        url = f"{self.base_url}/api/pull"
        payload = json.dumps({"model": self.model_name, "stream": True}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        digests: dict[str, tuple[int, int]] = {}
        t0 = time.monotonic()
        last_emit = 0.0

        try:
            self.status.emit(f"Ollama: скачивание {self.model_name}…", "#38bdf8")
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    if self.cancel_event.is_set():
                        raise DownloadCancelledError("Загрузка Ollama отменена пользователем.")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(data["error"])

                    st_text = data.get("status", "")
                    digest = data.get("digest")
                    total = int(data.get("total") or 0)
                    completed = int(data.get("completed") or 0)

                    if digest and total > 0:
                        digests[digest] = (completed, total)

                    now = time.monotonic()
                    if now - last_emit >= 0.15 or st_text == "success":
                        sum_comp = sum(c for c, _ in digests.values())
                        sum_tot = sum(t for _, t in digests.values())
                        dt = max(now - t0, 1e-6)
                        speed_mb = (sum_comp / (1024 ** 2)) / dt
                        pct = int(min(100, (sum_comp / sum_tot) * 100)) if sum_tot > 0 else 0
                        if st_text == "success":
                            pct = 100
                        info_txt = f"{speed_mb:.1f} MB/s" if sum_comp > 0 else st_text
                        self.progress.emit(
                            pct,
                            sum_comp / (1024 ** 3),
                            sum_tot / (1024 ** 3),
                            info_txt,
                        )
                        if st_text:
                            self.status.emit(f"Ollama: {st_text}", "#38bdf8")
                        last_emit = now

            self.status.emit("Ollama: загрузка завершена", "#22c55e")
            self.completed.emit(self.model_name)
        except DownloadCancelledError as exc:
            self.status.emit("Загрузка отменена", "#f59e0b")
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class RecursionWorker(QThread):
    status = Signal(str, str)        # message, color
    info = Signal(str, str)          # label, value
    exported = Signal(str)           # export directory path
    failed = Signal(str)
    finished_cleanly = Signal()

    def __init__(self, settings: dict):
        super().__init__()
        self.settings = settings
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.export_request_event = threading.Event()
        self.export_reason = "manual"
        self.iterations = 0
        self.started_at = None
        self.paused_total = 0.0
        self.last_pause_ts = None

        self.model = None
        self.config = None
        self.model_info = {}
        self.used_seed = None
        self.initial_state = None
        self.prev_state = None
        self.current_state = None
        self.state_window = None
        self.cache = None
        self.init_rms = None
        self.trajectory_rows = []
        self.device_name = "cpu"
        self.dtype = torch.float32

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()

    def toggle_pause(self) -> bool:
        if self.pause_event.is_set():
            if self.last_pause_ts is not None:
                self.paused_total += time.monotonic() - self.last_pause_ts
                self.last_pause_ts = None
            self.pause_event.clear()
            self.status.emit("Запущено", "#22c55e")
            return False
        else:
            self.last_pause_ts = time.monotonic()
            self.pause_event.set()
            self.status.emit("Пауза", "#f59e0b")
            if self.settings.get("export_on_pause", False):
                self.request_export("pause")
            return True

    def request_export(self, reason: str = "manual"):
        self.export_reason = reason
        self.export_request_event.set()

    def run(self):
        try:
            self._run_recursion()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished_cleanly.emit()

    def _effective_elapsed(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        if now is None:
            now = time.monotonic()
        extra_pause = (now - self.last_pause_ts) if self.last_pause_ts is not None else 0.0
        return max(0.0, now - self.started_at - self.paused_total - extra_pause)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        s = int(seconds)
        return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    @staticmethod
    def _tensor_stats(t: torch.Tensor) -> dict:
        tf = t.detach().float()
        finite_mask = torch.isfinite(tf)
        nan_count = int(torch.isnan(tf).sum().item())
        inf_count = int(torch.isinf(tf).sum().item())
        if finite_mask.any():
            vals = tf[finite_mask]
            return {
                "shape": list(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
                "l2_norm": float(torch.linalg.vector_norm(vals).item()),
                "rms": float(vals.pow(2).mean().sqrt().item()),
                "mean": float(vals.mean().item()),
                "std": float(vals.std().item()) if vals.numel() > 1 else 0.0,
                "min": float(vals.min().item()),
                "max": float(vals.max().item()),
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        return {
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "l2_norm": None,
            "rms": None,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "nan_count": nan_count,
            "inf_count": inf_count,
        }

    @staticmethod
    def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float | None:
        af = a.detach().float().reshape(-1)
        bf = b.detach().float().reshape(-1)
        na = torch.linalg.vector_norm(af)
        nb = torch.linalg.vector_norm(bf)
        if not (torch.isfinite(na) and torch.isfinite(nb)) or na.item() < 1e-12 or nb.item() < 1e-12:
            return None
        return float(torch.dot(af, bf).item() / (na.item() * nb.item()))

    def _summarize_cache(self, include_stats: bool = True) -> dict:
        if self.cache is None:
            return {"present": False}
        summary = {"present": True, "type": type(self.cache).__name__}
        seq_len = None
        if hasattr(self.cache, "get_seq_length"):
            try:
                seq_len = int(self.cache.get_seq_length())
            except Exception:
                seq_len = None
        summary["seq_length"] = seq_len

        layers = []
        if hasattr(self.cache, "key_cache") and hasattr(self.cache, "value_cache"):
            for i, (k, v) in enumerate(zip(self.cache.key_cache, self.cache.value_cache)):
                entry = {"layer": i}
                if isinstance(k, torch.Tensor):
                    entry["key"] = self._tensor_stats(k) if include_stats else {"shape": list(k.shape), "dtype": str(k.dtype)}
                if isinstance(v, torch.Tensor):
                    entry["value"] = self._tensor_stats(v) if include_stats else {"shape": list(v.shape), "dtype": str(v.dtype)}
                layers.append(entry)
        elif hasattr(self.cache, "layers"):
            for i, layer in enumerate(self.cache.layers):
                entry = {"layer": i, "type": type(layer).__name__}
                for attr in ("keys", "values", "conv_states", "recurrent_states"):
                    t = getattr(layer, attr, None)
                    if isinstance(t, torch.Tensor):
                        entry[attr] = self._tensor_stats(t) if include_stats else {"shape": list(t.shape), "dtype": str(t.dtype)}
                layers.append(entry)
        elif isinstance(self.cache, (tuple, list)):
            summary["num_entries"] = len(self.cache)
            for i, item in enumerate(self.cache[:64]):
                if isinstance(item, torch.Tensor):
                    layers.append({"index": i, "tensor": self._tensor_stats(item) if include_stats else {"shape": list(item.shape)}})
                elif isinstance(item, (tuple, list)):
                    sub = []
                    for st in item:
                        if isinstance(st, torch.Tensor):
                            sub.append(self._tensor_stats(st) if include_stats else {"shape": list(st.shape)})
                    if sub:
                        layers.append({"index": i, "tensors": sub})

        summary["layers_count"] = len(layers)
        summary["layers"] = layers
        return summary

    def _decode_posthoc_tokens(self, state_vec: torch.Tensor, top_k: int) -> dict:
        if self.model is None:
            return {"available": False, "reason": "Модель не загружена"}
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is None and hasattr(self.model, "get_output_embeddings"):
            lm_head = self.model.get_output_embeddings()
        if lm_head is None:
            return {"available": False, "reason": "У модели нет lm_head / output embeddings (попробуйте loader CausalLM)"}

        try:
            with torch.inference_mode():
                vec = state_vec[:, -1:, :].to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)
                logits = lm_head(vec)[0, -1, :].float()
                probs = torch.softmax(logits, dim=-1)
                top_vals, top_idx = torch.topk(probs, k=min(top_k, probs.shape[-1]))
                ids = top_idx.cpu().tolist()
                pvals = top_vals.cpu().tolist()

            tok_texts = []
            try:
                tok = AutoTokenizer.from_pretrained(
                    self.settings["model_path"],
                    revision=self.settings["revision"] or "main",
                    cache_dir=self.settings["cache_dir"] or str(HF_HUB_CACHE_DIR),
                    local_files_only=self.settings["local_files_only"],
                    trust_remote_code=self.settings["trust_remote_code"],
                )
                for tid in ids:
                    tok_texts.append(tok.decode([tid]))
            except Exception as exc:
                return {
                    "available": True,
                    "tokenizer_error": f"{type(exc).__name__}: {exc}",
                    "top_k": [{"id": tid, "prob": round(p, 6)} for tid, p in zip(ids, pvals)],
                }

            return {
                "available": True,
                "top_k": [
                    {"id": tid, "token": txt, "prob": round(p, 6)}
                    for tid, txt, p in zip(ids, tok_texts, pvals)
                ],
            }
        except Exception as exc:
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    def _export_context(self, reason: str = "stop") -> str:
        s = self.settings
        base_dir = Path(s["export_dir"] or str(DEFAULT_EXPORT_DIR))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = base_dir / f"rnd_{stamp}_{reason}_it{self.iterations}"
        out_dir.mkdir(parents=True, exist_ok=True)

        elapsed = self._effective_elapsed()
        metadata = {
            "app": APP_NAME,
            "backend": "huggingface",
            "timestamp": datetime.now().isoformat(),
            "reason": reason,
            "iterations": self.iterations,
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_formatted": self._format_duration(elapsed),
            "versions": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
            },
            "used_seed": self.used_seed,
            "model_info": self.model_info,
            "settings": {k: v for k, v in s.items() if k != "hf_token"},
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        posthoc = {
            "reason": reason,
            "iterations": self.iterations,
            "isolation_mode": s["isolation_mode"],
            "initial_state": self._tensor_stats(self.initial_state) if self.initial_state is not None else None,
            "current_state": self._tensor_stats(self.current_state) if self.current_state is not None else None,
            "cosine_cur_vs_init": (
                self._cosine_sim(self.current_state, self.initial_state)
                if (self.current_state is not None and self.initial_state is not None)
                else None
            ),
            "cosine_cur_vs_prev": (
                self._cosine_sim(self.current_state, self.prev_state)
                if (self.current_state is not None and self.prev_state is not None)
                else None
            ),
        }

        if s["export_cache_summary"]:
            posthoc["cache_summary"] = self._summarize_cache(include_stats=True)

        if s["export_posthoc_tokens"] and self.current_state is not None:
            posthoc["posthoc_lm_head_projection"] = self._decode_posthoc_tokens(
                self.current_state, int(s["posthoc_top_k"])
            )

        (out_dir / "posthoc_summary.json").write_text(
            json.dumps(posthoc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if s["export_states_pt"]:
            payload = {
                "iterations": self.iterations,
                "used_seed": self.used_seed,
                "model_info": self.model_info,
                "initial_state": self.initial_state.detach().cpu() if self.initial_state is not None else None,
                "prev_state": self.prev_state.detach().cpu() if self.prev_state is not None else None,
                "current_state": self.current_state.detach().cpu() if self.current_state is not None else None,
                "state_window": self.state_window.detach().cpu() if self.state_window is not None else None,
            }
            if s["export_cache_summary"]:
                payload["cache_summary"] = self._summarize_cache(include_stats=True)
            torch.save(payload, out_dir / "states_snapshot.pt")

        if self.trajectory_rows:
            csv_path = out_dir / "trajectory.csv"
            fieldnames = list(self.trajectory_rows[0].keys())
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.trajectory_rows)

        self.info.emit("Статус экспорта", f"Сохранено: {out_dir.name}")
        self.exported.emit(str(out_dir))
        return str(out_dir)

    def _run_recursion(self):
        s = self.settings
        model_path = s["model_path"]
        if not model_path:
            raise ValueError("Укажите локальный путь или Hugging Face model ID.")

        cache_dir = s["cache_dir"] or str(HF_HUB_CACHE_DIR)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

        try:
            import huggingface_hub.constants as hf_constants
            hf_constants.HF_HUB_DISABLE_XET = bool(s["disable_xet"])
        except Exception:
            pass

        if s["disable_xet"]:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        else:
            os.environ.pop("HF_HUB_DISABLE_XET", None)
        if s["hf_endpoint"]:
            os.environ["HF_ENDPOINT"] = s["hf_endpoint"]
        if s["no_cuda_caching"]:
            os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"

        if s["deterministic"]:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.cuda.is_available():
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
        else:
            torch.use_deterministic_algorithms(False)

        if torch.cuda.is_available() and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            prec = s["fp32_precision"]
            if prec in ("ieee", "tf32"):
                try:
                    torch.backends.cuda.matmul.fp32_precision = prec
                except Exception:
                    pass

        self.status.emit("Загрузка конфигурации…", "#eab308")
        revision = s["revision"] or "main"
        config_kwargs = {
            "trust_remote_code": s["trust_remote_code"],
            "revision": revision,
            "local_files_only": s["local_files_only"],
            "cache_dir": cache_dir,
        }
        if s["hf_token"]:
            config_kwargs["token"] = s["hf_token"]

        config = AutoConfig.from_pretrained(model_path, **config_kwargs)
        self.config = config
        text_cfg = getattr(config, "text_config", config)

        hidden_size = (
            getattr(text_cfg, "hidden_size", None)
            or getattr(text_cfg, "n_embd", None)
            or getattr(text_cfg, "d_model", None)
        )
        if hidden_size is None:
            raise RuntimeError(
                f"Не удалось определить hidden_size в конфигурации {type(text_cfg).__name__}."
            )

        device_name = s["device"]
        if device_name == "Авто":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA выбрана, но PyTorch не видит CUDA.")
        self.device_name = device_name

        dtype_map = {
            "Авто": None,
            "FP32": torch.float32,
            "FP16": torch.float16,
            "BF16": torch.bfloat16,
        }
        dtype = dtype_map[s["dtype"]]
        if dtype is None:
            if device_name == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        if device_name == "cpu" and dtype == torch.float16:
            dtype = torch.float32
        self.dtype = dtype

        self.status.emit("Загрузка весов в память…", "#eab308")
        load_args = {
            "trust_remote_code": s["trust_remote_code"],
            "low_cpu_mem_usage": s["low_cpu_mem_usage"],
            "revision": revision,
            "local_files_only": s["local_files_only"],
            "cache_dir": cache_dir,
            "dtype": dtype,
        }
        if s["hf_token"]:
            load_args["token"] = s["hf_token"]
        if s["attention"] != "Авто":
            load_args["attn_implementation"] = s["attention"]
        if s["use_kernels"]:
            load_args["use_kernels"] = True

        quant = s["quantization"]
        if quant == "INT8":
            load_args["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quant in ("NF4", "FP4"):
            load_args["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4" if quant == "NF4" else "fp4",
                bnb_4bit_use_double_quant=bool(s["bnb_double_quant"]),
                bnb_4bit_compute_dtype=dtype,
            )

        if s["device_map"] != "off":
            load_args["device_map"] = s["device_map"]

        loader_cls = AutoModelForCausalLM if s["loader"] == "CausalLM" else AutoModel
        model = loader_cls.from_pretrained(model_path, **load_args)
        if "device_map" not in load_args and quant == "Нет":
            model.to(device_name)
        model.eval()
        self.model = model

        if s["torch_compile"] != "off" and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode=s["torch_compile"])
                self.model = model
            except Exception as exc:
                self.info.emit("Статус экспорта", f"compile пропущен: {type(exc).__name__}")

        embed_layer = model.get_input_embeddings()
        if embed_layer is None:
            raise RuntimeError("Модель не предоставляет input embeddings.")

        input_device = embed_layer.weight.device
        param_count = sum(p.numel() for p in model.parameters())
        size_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 3)
        architecture = getattr(text_cfg, "model_type", getattr(config, "model_type", type(model).__name__))

        self.model_info = {
            "model_path": model_path,
            "name": Path(model_path).name or model_path,
            "architecture": str(architecture),
            "loader": s["loader"],
            "revision": revision,
            "param_count": param_count,
            "size_gib": round(size_gib, 3),
            "hidden_size": hidden_size,
            "device": str(input_device),
            "dtype": str(dtype).replace("torch.", ""),
            "quantization": quant,
        }

        self.info.emit("Модель", self.model_info["name"])
        self.info.emit("Архитектура", self.model_info["architecture"])
        self.info.emit("Параметры", f"{param_count / 1e9:.2f} млрд")
        self.info.emit("Размер весов в памяти", f"≈ {size_gib:.2f} GiB")
        self.info.emit("Размерность состояния", str(hidden_size))
        self.info.emit("Устройство", f"{str(input_device).upper()} / {self.model_info['dtype']}")
        self.info.emit("Рекурсия", f"{s['depth']} проход(а/ов) • кэш: {'вкл' if s['use_cache'] else 'выкл'}")

        if s["seed_source"] == "os.urandom":
            self.used_seed = int.from_bytes(os.urandom(4), "little")
        else:
            self.used_seed = int(s["seed"])

        with torch.inference_mode():
            emb_weight = embed_layer.weight
            if s["init_scale"] > 0:
                scale = float(s["init_scale"])
            else:
                est = float(emb_weight.detach().float().std().item())
                scale = est if (torch.isfinite(torch.tensor(est)) and est > 0) else 0.02

            init_mode = s["initial_state"]
            if init_mode == "Нулевое":
                state = torch.zeros((1, 1, hidden_size), device=input_device, dtype=dtype)
            elif init_mode == "BOS embedding":
                bos_id = getattr(text_cfg, "bos_token_id", getattr(config, "bos_token_id", None))
                if bos_id is None:
                    raise RuntimeError("У модели не задан bos_token_id.")
                token = torch.tensor([[bos_id]], device=input_device, dtype=torch.long)
                state = embed_layer(token).to(device=input_device, dtype=dtype)
            elif init_mode == "EOS embedding":
                eos_id = getattr(text_cfg, "eos_token_id", getattr(config, "eos_token_id", None))
                if eos_id is None:
                    raise RuntimeError("У модели не задан eos_token_id.")
                token = torch.tensor([[eos_id]], device=input_device, dtype=torch.long)
                state = embed_layer(token).to(device=input_device, dtype=dtype)
            elif init_mode == "Среднее эмбеддингов":
                mean_vec = emb_weight.detach().float().mean(dim=0, keepdim=True).unsqueeze(0)
                state = mean_vec.to(device=input_device, dtype=dtype)
            elif init_mode == "Вектор из файла (.pt)":
                vec_path = s["state_file_path"]
                if not vec_path or not Path(vec_path).exists():
                    raise ValueError("Укажите существующий .pt файл начального состояния.")
                loaded = torch.load(vec_path, map_location=input_device, weights_only=True)
                if isinstance(loaded, dict):
                    loaded = loaded.get("current_state", loaded.get("initial_state"))
                if not isinstance(loaded, torch.Tensor):
                    raise ValueError("Файл не содержит тензор состояния.")
                state = loaded.reshape(1, -1, hidden_size)[:, -1:, :].to(device=input_device, dtype=dtype)
            elif init_mode == "Текстовый сид (однократно)":
                text_seed = s["text_seed"].strip()
                if not text_seed:
                    raise ValueError("Введите текст для однократной инициализации.")
                tok = AutoTokenizer.from_pretrained(
                    model_path,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=s["local_files_only"],
                    trust_remote_code=s["trust_remote_code"],
                )
                ids = tok(text_seed, return_tensors="pt")["input_ids"].to(input_device)
                embeds = embed_layer(ids).to(device=input_device, dtype=dtype)
                state = embeds.mean(dim=1, keepdim=True)
            else:
                gen = torch.Generator(device=input_device)
                gen.manual_seed(self.used_seed)
                state = (
                    torch.randn((1, 1, hidden_size), device=input_device, dtype=torch.float32, generator=gen)
                    * scale
                ).to(dtype)

            self.initial_state = state.detach().clone()
            self.prev_state = state.detach().clone()
            self.current_state = state.detach().clone()
            self.init_rms = (
                state.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            )

            seq_len = max(1, int(s["seq_len"]))
            window_buf = state.detach().clone() if seq_len > 1 else None
            self.state_window = window_buf

            use_cache = bool(s["use_cache"])
            max_cache_len = int(s["max_cache_len"])
            pos_policy = s["position_policy"]
            pos_cycle_len = max(1, int(s["pos_cycle_len"]))
            alpha = float(s["residual_alpha"])
            norm_mode = s["normalize"]
            clip_val = float(s["clip_val"])
            noise_std = float(s["noise_std"])
            noise_every = max(1, int(s["noise_every"]))
            max_iter = int(s["max_iterations"])
            sleep_sec = max(0.0, int(s["sleep_ms"]) / 1000.0)
            is_causal_lm = s["loader"] == "CausalLM"
            is_research = s["isolation_mode"] == "Телеметрия траектории (Research)"
            sample_every = max(1, int(s["sample_every"]))

            if s["warmup"]:
                _ = model(
                    inputs_embeds=state,
                    use_cache=False,
                    return_dict=True,
                    output_hidden_states=is_causal_lm,
                )

            self.status.emit("Запущено", "#22c55e")
            self.started_at = time.monotonic()
            last_report = self.started_at
            last_iters = 0
            noise_gen = torch.Generator(device=input_device)
            noise_gen.manual_seed((self.used_seed + 1337) & 0x7FFFFFFF)

            while not self.stop_event.is_set():
                if self.export_request_event.is_set():
                    self.export_request_event.clear()
                    self._export_context(reason=self.export_reason)

                if self.pause_event.is_set():
                    time.sleep(0.05)
                    continue

                for _ in range(s["depth"]):
                    if self.stop_event.is_set() or self.pause_event.is_set():
                        break
                    if max_iter > 0 and self.iterations >= max_iter:
                        self.stop_event.set()
                        break

                    model_input = window_buf if (window_buf is not None and not use_cache) else state
                    fwd_kwargs = {
                        "inputs_embeds": model_input,
                        "use_cache": use_cache,
                        "return_dict": True,
                    }
                    if is_causal_lm:
                        fwd_kwargs["output_hidden_states"] = True
                    if use_cache and self.cache is not None:
                        fwd_kwargs["past_key_values"] = self.cache

                    if pos_policy != "Авто":
                        cur_len = model_input.shape[1]
                        if pos_policy == "Фикс (0)":
                            pos_ids = torch.zeros((1, cur_len), device=input_device, dtype=torch.long)
                        elif pos_policy == "Цикл (t mod L)":
                            start_p = self.iterations % pos_cycle_len
                            pos_ids = (
                                torch.arange(start_p, start_p + cur_len, device=input_device, dtype=torch.long)
                                % pos_cycle_len
                            ).unsqueeze(0)
                        else:
                            pos_ids = torch.arange(
                                self.iterations, self.iterations + cur_len, device=input_device, dtype=torch.long
                            ).unsqueeze(0)
                        fwd_kwargs["position_ids"] = pos_ids

                    output = model(**fwd_kwargs)
                    if use_cache:
                        self.cache = getattr(output, "past_key_values", None)
                        if max_cache_len > 0 and self.iterations > 0 and self.iterations % max_cache_len == 0:
                            self.cache = None

                    next_hidden = getattr(output, "last_hidden_state", None)
                    if next_hidden is None and getattr(output, "hidden_states", None):
                        next_hidden = output.hidden_states[-1]
                    if next_hidden is None:
                        raise RuntimeError(
                            "Модель не вернула last_hidden_state или hidden_states. "
                            "Попробуйте сменить класс загрузки."
                        )

                    cand = next_hidden[:, -1:, :].detach()
                    self.prev_state = state.detach()

                    if alpha < 1.0:
                        state = ((1.0 - alpha) * state.float() + alpha * cand.float()).to(dtype)
                    else:
                        state = cand

                    if noise_std > 0 and (self.iterations % noise_every == 0):
                        eps = torch.randn(
                            state.shape, device=input_device, dtype=torch.float32, generator=noise_gen
                        ) * noise_std
                        state = (state.float() + eps).to(dtype)

                    if norm_mode == "L2_unit":
                        denom = torch.linalg.vector_norm(state.float(), dim=-1, keepdim=True)
                        state = (state.float() / denom.clamp_min(1e-8)).to(dtype)
                    elif norm_mode == "RMS_match_init":
                        rms = state.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                        state = (state.float() * (self.init_rms / rms)).to(dtype)
                    elif norm_mode == "LayerNorm":
                        sf = state.float()
                        mu = sf.mean(dim=-1, keepdim=True)
                        sd = sf.std(dim=-1, keepdim=True).clamp_min(1e-6)
                        state = ((sf - mu) / sd).to(dtype)
                    elif norm_mode == "Clipping":
                        state = state.float().clamp(-clip_val, clip_val).to(dtype)

                    self.current_state = state.detach()
                    if window_buf is not None:
                        window_buf = torch.cat([window_buf, state.detach()], dim=1)[:, -seq_len:, :]
                        self.state_window = window_buf

                    self.iterations += 1

                    if is_research and (self.iterations % sample_every == 0):
                        st = self._tensor_stats(state)
                        self.trajectory_rows.append(
                            {
                                "iteration": self.iterations,
                                "elapsed_s": round(self._effective_elapsed(), 4),
                                "l2_norm": st["l2_norm"],
                                "rms": st["rms"],
                                "std": st["std"],
                                "cos_vs_init": self._cosine_sim(state, self.initial_state),
                                "cos_vs_prev": self._cosine_sim(state, self.prev_state),
                                "nan_count": st["nan_count"],
                                "inf_count": st["inf_count"],
                            }
                        )

                    if sleep_sec > 0:
                        time.sleep(sleep_sec)

                now = time.monotonic()
                if now - last_report >= 1.0:
                    elapsed = self._effective_elapsed(now)
                    rate = (self.iterations - last_iters) / max(now - last_report, 1e-6)
                    if s["show_iterations"]:
                        self.info.emit("Проходы рекурсии", f"{self.iterations:,}".replace(",", " "))
                    if s["show_rate"]:
                        self.info.emit("Циклов/сек", f"{rate:.2f}")
                    if s["show_runtime"]:
                        self.info.emit("Время работы", self._format_duration(elapsed))
                    if s["show_gpu"] and torch.cuda.is_available():
                        used = torch.cuda.memory_allocated() / (1024 ** 3)
                        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                        self.info.emit("Память GPU", f"{used:.2f} / {reserved:.2f} GiB")
                    last_report = now
                    last_iters = self.iterations

            if s["auto_export_on_stop"] or self.export_request_event.is_set():
                self.export_request_event.clear()
                self._export_context(reason="stop")

            if s["show_iterations"]:
                self.info.emit("Проходы рекурсии", f"{self.iterations:,}".replace(",", " "))
            if s["show_runtime"]:
                self.info.emit("Время работы", self._format_duration(self._effective_elapsed()))
            self.status.emit("Остановлено", "#f59e0b")

        if s["secure_wipe"]:
            for t in (self.initial_state, self.prev_state, self.current_state, self.state_window):
                if isinstance(t, torch.Tensor):
                    try:
                        t.zero_()
                    except Exception:
                        pass
            self.initial_state = None
            self.prev_state = None
            self.current_state = None
            self.state_window = None
            self.cache = None

        self.model = None
        gc.collect()
        if device_name == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


class OllamaRecursionWorker(QThread):
    status = Signal(str, str)
    info = Signal(str, str)
    exported = Signal(str)
    failed = Signal(str)
    finished_cleanly = Signal()

    def __init__(self, settings: dict):
        super().__init__()
        self.settings = settings
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.export_request_event = threading.Event()
        self.export_reason = "manual"
        self.iterations = 0
        self.started_at = None
        self.paused_total = 0.0
        self.last_pause_ts = None
        self.records = []
        self.last_text = ""

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()

    def toggle_pause(self) -> bool:
        if self.pause_event.is_set():
            if self.last_pause_ts is not None:
                self.paused_total += time.monotonic() - self.last_pause_ts
                self.last_pause_ts = None
            self.pause_event.clear()
            self.status.emit("Запущено (Ollama)", "#22c55e")
            return False
        else:
            self.last_pause_ts = time.monotonic()
            self.pause_event.set()
            self.status.emit("Пауза (Ollama)", "#f59e0b")
            if self.settings.get("export_on_pause", False):
                self.request_export("pause")
            return True

    def request_export(self, reason: str = "manual"):
        self.export_reason = reason
        self.export_request_event.set()

    def _effective_elapsed(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        if now is None:
            now = time.monotonic()
        extra_pause = (now - self.last_pause_ts) if self.last_pause_ts is not None else 0.0
        return max(0.0, now - self.started_at - self.paused_total - extra_pause)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        s = int(seconds)
        return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    def _export_context(self, reason: str = "stop") -> str:
        s = self.settings
        base_dir = Path(s["export_dir"] or str(DEFAULT_EXPORT_DIR))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = base_dir / f"rnd_ollama_{stamp}_{reason}_it{self.iterations}"
        out_dir.mkdir(parents=True, exist_ok=True)

        elapsed = self._effective_elapsed()
        metadata = {
            "app": APP_NAME,
            "backend": "ollama",
            "timestamp": datetime.now().isoformat(),
            "reason": reason,
            "iterations": self.iterations,
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_formatted": self._format_duration(elapsed),
            "settings": {k: v for k, v in s.items() if k != "hf_token"},
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        posthoc = {
            "reason": reason,
            "iterations": self.iterations,
            "records_count": len(self.records),
            "last_text_length": len(self.last_text),
            "last_text_preview": self.last_text[:1000] if s["isolation_mode"] != "Строго ненаблюдаемый (Blind Black-Box)" else "(скрыто в слепом режиме)",
        }
        (out_dir / "posthoc_summary.json").write_text(
            json.dumps(posthoc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if self.records:
            with (out_dir / "ollama_transcript.jsonl").open("w", encoding="utf-8") as fh:
                for rec in self.records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.info.emit("Статус экспорта", f"Сохранено: {out_dir.name}")
        self.exported.emit(str(out_dir))
        return str(out_dir)

    def _call_ollama_stream(self, url: str, body: dict, is_chat: bool) -> tuple[str, dict]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks = []
        final_stats = {}
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                if self.stop_event.is_set():
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "error" in obj:
                    raise RuntimeError(obj["error"])
                if is_chat:
                    msg = obj.get("message") or {}
                    piece = msg.get("content", "")
                else:
                    piece = obj.get("response", "")
                if piece:
                    chunks.append(piece)
                if obj.get("done"):
                    final_stats = {
                        "prompt_eval_count": obj.get("prompt_eval_count"),
                        "eval_count": obj.get("eval_count"),
                        "total_duration": obj.get("total_duration"),
                        "eval_duration": obj.get("eval_duration"),
                    }
                    break
        return "".join(chunks), final_stats

    def run(self):
        try:
            self._run_loop()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.finished_cleanly.emit()

    def _run_loop(self):
        s = self.settings
        base_url = s["ollama_url"].rstrip("/")
        model_name = s["ollama_model"].strip()
        if not model_name:
            raise ValueError("Укажите имя модели Ollama.")

        is_chat = s["ollama_endpoint"] == "/api/chat"
        url = f"{base_url}{'/api/chat' if is_chat else '/api/generate'}"
        max_iter = int(s["max_iterations"])
        sleep_sec = max(0.0, int(s["sleep_ms"]) / 1000.0)
        keep_turns = max(1, int(s["ollama_history_turns"]))
        store_transcript = s["isolation_mode"] != "Строго ненаблюдаемый (Blind Black-Box)"

        options = {
            "num_ctx": int(s["ollama_num_ctx"]),
            "num_predict": int(s["ollama_num_predict"]),
            "temperature": float(s["ollama_temperature"]),
            "top_p": float(s["ollama_top_p"]),
            "top_k": int(s["ollama_top_k"]),
            "repeat_penalty": float(s["ollama_repeat_penalty"]),
        }
        if s["seed_source"] == "Фиксированный":
            options["seed"] = int(s["seed"])

        seed_text = s["text_seed"].strip() or "Continue your internal stream of thought."
        system_prompt = s["ollama_system_prompt"].strip()
        cur_prompt = seed_text
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": seed_text})

        self.info.emit("Модель", model_name)
        self.info.emit("Архитектура", f"Ollama ({s['ollama_endpoint']})")
        self.info.emit("Параметры", f"num_ctx={options['num_ctx']}, num_predict={options['num_predict']}")
        self.info.emit("Устройство", f"Ollama server: {base_url}")
        self.info.emit("Рекурсия", "Текстовый замкнутый контур")

        self.status.emit("Запущено (Ollama)", "#22c55e")
        self.started_at = time.monotonic()
        last_report = self.started_at
        last_iters = 0

        while not self.stop_event.is_set():
            if self.export_request_event.is_set():
                self.export_request_event.clear()
                self._export_context(reason=self.export_reason)

            if self.pause_event.is_set():
                time.sleep(0.05)
                continue

            if max_iter > 0 and self.iterations >= max_iter:
                self.stop_event.set()
                break

            if is_chat:
                body = {
                    "model": model_name,
                    "messages": messages,
                    "stream": True,
                    "keep_alive": s["ollama_keep_alive"] or "5m",
                    "options": options,
                }
            else:
                body = {
                    "model": model_name,
                    "prompt": cur_prompt,
                    "stream": True,
                    "raw": bool(s["ollama_raw"]),
                    "keep_alive": s["ollama_keep_alive"] or "5m",
                    "options": options,
                }
                if system_prompt and not s["ollama_raw"]:
                    body["system"] = system_prompt

            reply_text, stats = self._call_ollama_stream(url, body, is_chat=is_chat)
            if self.stop_event.is_set() and not reply_text:
                break

            self.last_text = reply_text
            self.iterations += 1

            if store_transcript:
                self.records.append(
                    {
                        "iteration": self.iterations,
                        "timestamp": datetime.now().isoformat(),
                        "response": reply_text,
                        "stats": stats,
                    }
                )

            if is_chat:
                messages.append({"role": "assistant", "content": reply_text})
                messages.append({"role": "user", "content": reply_text or seed_text})
                sys_part = [m for m in messages if m["role"] == "system"]
                non_sys = [m for m in messages if m["role"] != "system"]
                if len(non_sys) > keep_turns * 2:
                    non_sys = non_sys[-(keep_turns * 2):]
                messages = sys_part + non_sys
            else:
                cur_prompt = reply_text or seed_text

            now = time.monotonic()
            if now - last_report >= 0.8:
                elapsed = self._effective_elapsed(now)
                rate = (self.iterations - last_iters) / max(now - last_report, 1e-6)
                if s["show_iterations"]:
                    self.info.emit("Проходы рекурсии", f"{self.iterations:,}".replace(",", " "))
                if s["show_rate"]:
                    self.info.emit("Циклов/сек", f"{rate:.2f}")
                if s["show_runtime"]:
                    self.info.emit("Время работы", self._format_duration(elapsed))
                last_report = now
                last_iters = self.iterations

            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if s["auto_export_on_stop"] or self.export_request_event.is_set():
            self.export_request_event.clear()
            self._export_context(reason="stop")

        if s["secure_wipe"]:
            self.records.clear()
            self.last_text = ""

        if s["show_iterations"]:
            self.info.emit("Проходы рекурсии", f"{self.iterations:,}".replace(",", " "))
        if s["show_runtime"]:
            self.info.emit("Время работы", self._format_duration(self._effective_elapsed()))
        self.status.emit("Остановлено", "#f59e0b")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1040, 840)
        self.worker = None
        self.dl_worker = None
        self._build_ui()
        self._apply_style()

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(widget)
        return area

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setSpacing(10)

        heading = QLabel("RECURSIVE NEURAL DYNAMICS")
        heading.setObjectName("heading")
        sub = QLabel(
            f"Локальный кэш: {CACHE_ROOT} • Hugging Face (вектор) + Ollama (текст)"
        )
        sub.setObjectName("subtitle")
        main_layout.addWidget(heading)
        main_layout.addWidget(sub)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        # --- TAB 1: RUN & STATUS ---
        tab_run = QWidget()
        run_layout = QVBoxLayout(tab_run)

        model_box = QGroupBox("Бэкенд и загрузка модели")
        model_form = QFormLayout(model_box)

        self.backend_combo = QComboBox()
        self.backend_combo.addItems([
            "Hugging Face (векторная рекурсия)",
            "Ollama (текстовая рекурсия)",
        ])
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        model_form.addRow("Бэкенд запуска", self.backend_combo)

        self.preset_combo = QComboBox()
        self.preset_combo.addItem("— Выберите рекомендованную модель HF —", "")
        for repo_id, desc in RECOMMENDED_MODELS:
            self.preset_combo.addItem(desc, repo_id)
        self.preset_combo.currentIndexChanged.connect(self._apply_preset)
        model_form.addRow("Пресет HF", self.preset_combo)

        path_row = QHBoxLayout()
        self.model_path = QLineEdit("Qwen/Qwen3.5-0.8B")
        self.model_path.setPlaceholderText("Путь к локальной модели или Hugging Face ID")
        browse_btn = QPushButton("Обзор…")
        browse_btn.clicked.connect(self._browse_model)
        path_row.addWidget(self.model_path, 1)
        path_row.addWidget(browse_btn)
        model_form.addRow("Путь / HF ID", path_row)

        dl_row = QHBoxLayout()
        self.dl_btn = QPushButton("↓ Скачать (HF)")
        self.dl_cancel_btn = QPushButton("Отменить")
        self.dl_cancel_btn.setEnabled(False)
        self.dl_btn.clicked.connect(self._start_download)
        self.dl_cancel_btn.clicked.connect(self._cancel_download)
        self.dl_bar = QProgressBar()
        self.dl_bar.setRange(0, 100)
        self.dl_bar.setValue(0)
        self.dl_bar.setFormat("%p%")
        self.dl_info = QLabel("Ожидание загрузки")
        self.dl_info.setObjectName("infoKey")
        dl_row.addWidget(self.dl_btn)
        dl_row.addWidget(self.dl_cancel_btn)
        dl_row.addWidget(self.dl_bar, 1)
        dl_row.addWidget(self.dl_info)
        model_form.addRow("Загрузка модели", dl_row)
        run_layout.addWidget(model_box)

        status_group = QGroupBox("Внешнее состояние эксперимента")
        status_layout = QVBoxLayout(status_group)
        self.status_label = QLabel("Ожидание")
        self.status_label.setObjectName("status")
        self.status_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.status_label)

        self.info_grid = QGridLayout()
        self.info_labels = {}
        info_keys = [
            "Модель", "Архитектура",
            "Параметры", "Размер весов в памяти",
            "Размерность состояния", "Устройство",
            "Рекурсия", "Проходы рекурсии",
            "Циклов/сек", "Время работы",
            "Память GPU", "Статус экспорта",
        ]
        for i, key in enumerate(info_keys):
            k = QLabel(key)
            k.setObjectName("infoKey")
            v = QLabel("—")
            v.setObjectName("infoValue")
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.info_grid.addWidget(k, i // 2, (i % 2) * 2)
            self.info_grid.addWidget(v, i // 2, (i % 2) * 2 + 1)
            self.info_labels[key] = v
        status_layout.addLayout(self.info_grid)
        run_layout.addWidget(status_group)

        controls = QHBoxLayout()
        self.start_btn = QPushButton("▶  СТАРТ")
        self.start_btn.setObjectName("start")
        self.pause_btn = QPushButton("⏸  ПАУЗА")
        self.pause_btn.setEnabled(False)
        self.export_btn = QPushButton("💾  ЭКСПОРТ КОНТЕКСТА")
        self.export_btn.setEnabled(False)
        self.stop_btn = QPushButton("■  СТОП")
        self.stop_btn.setObjectName("stop")
        self.stop_btn.setEnabled(False)

        self.start_btn.clicked.connect(self._start)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.export_btn.clicked.connect(self._manual_export)
        self.stop_btn.clicked.connect(self._stop)

        controls.addWidget(self.start_btn)
        controls.addWidget(self.pause_btn)
        controls.addWidget(self.export_btn)
        controls.addWidget(self.stop_btn)
        run_layout.addLayout(controls)

        note = QLabel(
            f"Все кэши HF и PyTorch сохраняются в {CACHE_ROOT}. Экспорт пишется в {DEFAULT_EXPORT_DIR}. "
            "Для Ollama используйте вкладку «Модель и загрузка»."
        )
        note.setObjectName("note")
        note.setWordWrap(True)
        run_layout.addWidget(note)
        run_layout.addStretch(1)
        self.tabs.addTab(tab_run, "Запуск и статус")

        # --- TAB 2: MODEL & BACKEND ---
        tab_model = QWidget()
        tm_layout = QVBoxLayout(tab_model)

        grp_ollama = QGroupBox("Ollama (локальный сервер)")
        fm_ol = QFormLayout(grp_ollama)
        self.ollama_url = QLineEdit("http://localhost:11434")
        ol_models_row = QHBoxLayout()
        self.ollama_model = QLineEdit("qwen3:4b")
        self.ollama_model.setPlaceholderText("Например: qwen3:4b, llama3.2:3b, gemma3:4b")
        self.ollama_list_combo = QComboBox()
        self.ollama_list_combo.currentTextChanged.connect(self._pick_ollama_model)
        ol_refresh_btn = QPushButton("↻ Обновить список")
        ol_refresh_btn.clicked.connect(self._refresh_ollama_models)
        ol_models_row.addWidget(self.ollama_list_combo, 1)
        ol_models_row.addWidget(ol_refresh_btn)

        self.ollama_endpoint = QComboBox()
        self.ollama_endpoint.addItems(["/api/generate", "/api/chat"])
        self.ollama_system = QLineEdit("")
        self.ollama_system.setPlaceholderText("Необязательный system prompt")
        self.ollama_num_ctx = QSpinBox()
        self.ollama_num_ctx.setRange(256, 262144)
        self.ollama_num_ctx.setValue(4096)
        self.ollama_num_predict = QSpinBox()
        self.ollama_num_predict.setRange(1, 32768)
        self.ollama_num_predict.setValue(256)
        self.ollama_temp = QDoubleSpinBox()
        self.ollama_temp.setRange(0.0, 2.0)
        self.ollama_temp.setSingleStep(0.05)
        self.ollama_temp.setValue(0.8)
        self.ollama_top_p = QDoubleSpinBox()
        self.ollama_top_p.setRange(0.0, 1.0)
        self.ollama_top_p.setSingleStep(0.05)
        self.ollama_top_p.setValue(0.95)
        self.ollama_top_k = QSpinBox()
        self.ollama_top_k.setRange(1, 500)
        self.ollama_top_k.setValue(40)
        self.ollama_repeat_penalty = QDoubleSpinBox()
        self.ollama_repeat_penalty.setRange(0.5, 2.0)
        self.ollama_repeat_penalty.setSingleStep(0.05)
        self.ollama_repeat_penalty.setValue(1.1)
        self.ollama_keep_alive = QLineEdit("5m")
        self.ollama_history_turns = QSpinBox()
        self.ollama_history_turns.setRange(1, 200)
        self.ollama_history_turns.setValue(8)
        self.ollama_raw = QCheckBox("raw mode (обход шаблона в /api/generate)")

        ol_env_hint = QLineEdit(f"set OLLAMA_MODELS={OLLAMA_MODELS_DIR} && ollama serve")
        ol_env_hint.setReadOnly(True)

        fm_ol.addRow("Ollama URL", self.ollama_url)
        fm_ol.addRow("Имя модели Ollama", self.ollama_model)
        fm_ol.addRow("Установленные модели", ol_models_row)
        fm_ol.addRow("Команда запуска с локальным кэшем", ol_env_hint)
        fm_ol.addRow("Endpoint", self.ollama_endpoint)
        fm_ol.addRow("System prompt", self.ollama_system)
        fm_ol.addRow("num_ctx", self.ollama_num_ctx)
        fm_ol.addRow("num_predict (токенов за шаг)", self.ollama_num_predict)
        fm_ol.addRow("temperature", self.ollama_temp)
        fm_ol.addRow("top_p", self.ollama_top_p)
        fm_ol.addRow("top_k", self.ollama_top_k)
        fm_ol.addRow("repeat_penalty", self.ollama_repeat_penalty)
        fm_ol.addRow("keep_alive", self.ollama_keep_alive)
        fm_ol.addRow("Окно истории (/api/chat)", self.ollama_history_turns)
        fm_ol.addRow("", self.ollama_raw)
        tm_layout.addWidget(grp_ollama)

        grp_load = QGroupBox("Hugging Face: параметры загрузки и бэкенда")
        fm_load = QFormLayout(grp_load)

        self.loader_combo = QComboBox()
        self.loader_combo.addItems(["AutoModel", "CausalLM"])
        self.revision_edit = QLineEdit("main")
        self.cache_dir_edit = QLineEdit(str(HF_HUB_CACHE_DIR))
        self.local_only = QCheckBox("Офлайн-режим (local_files_only)")
        self.trust = QCheckBox("Разрешить trust_remote_code")
        self.low_cpu = QCheckBox("low_cpu_mem_usage")
        self.low_cpu.setChecked(True)
        self.use_kernels = QCheckBox("Использовать оптимизированные ядра Hub (use_kernels)")

        self.device = QComboBox()
        self.device.addItems(["Авто", "cuda", "cpu", "mps"])
        self.device_map = QComboBox()
        self.device_map.addItems(["off", "auto", "balanced", "sequential"])
        self.dtype = QComboBox()
        self.dtype.addItems(["Авто", "BF16", "FP16", "FP32"])
        self.quantization = QComboBox()
        self.quantization.addItems(["Нет", "NF4", "FP4", "INT8"])
        self.bnb_double_quant = QCheckBox("Двойная квантизация BitsAndBytes (4-bit)")
        self.bnb_double_quant.setChecked(True)
        self.attention = QComboBox()
        self.attention.addItems(["Авто", "sdpa", "eager", "flash_attention_2"])
        self.fp32_precision = QComboBox()
        self.fp32_precision.addItems(["По умолчанию", "ieee", "tf32"])
        self.torch_compile = QComboBox()
        self.torch_compile.addItems(["off", "default", "reduce-overhead"])

        fm_load.addRow("Класс загрузчика", self.loader_combo)
        fm_load.addRow("Revision (ветка / SHA)", self.revision_edit)
        fm_load.addRow("Каталог кэша HF", self.cache_dir_edit)
        fm_load.addRow("Устройство", self.device)
        fm_load.addRow("device_map", self.device_map)
        fm_load.addRow("Точность (dtype)", self.dtype)
        fm_load.addRow("Квантизация", self.quantization)
        fm_load.addRow("", self.bnb_double_quant)
        fm_load.addRow("Attention backend", self.attention)
        fm_load.addRow("Точность FP32 matmul", self.fp32_precision)
        fm_load.addRow("torch.compile", self.torch_compile)
        fm_load.addRow("", self.local_only)
        fm_load.addRow("", self.trust)
        fm_load.addRow("", self.low_cpu)
        fm_load.addRow("", self.use_kernels)
        tm_layout.addWidget(grp_load)

        grp_hf = QGroupBox("Сеть Hugging Face")
        fm_hf = QFormLayout(grp_hf)
        self.disable_xet = QCheckBox("Отключить hf-xet (рекомендуется против зависаний прогресса)")
        self.disable_xet.setChecked(True)
        self.hf_endpoint = QLineEdit("")
        self.hf_endpoint.setPlaceholderText("Необязательно, например https://hf-mirror.com")
        self.hf_token = QLineEdit("")
        self.hf_token.setEchoMode(QLineEdit.Password)
        self.hf_token.setPlaceholderText("Токен HF для закрытых репозиториев")
        fm_hf.addRow("", self.disable_xet)
        fm_hf.addRow("HF_ENDPOINT", self.hf_endpoint)
        fm_hf.addRow("HF_TOKEN", self.hf_token)
        tm_layout.addWidget(grp_hf)
        tm_layout.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(tab_model), "Модель и загрузка")

        # --- TAB 3: RECURSION DYNAMICS ---
        tab_rec = QWidget()
        tr_layout = QVBoxLayout(tab_rec)

        grp_rec = QGroupBox("Параметры замкнутого контура")
        fm_rec = QFormLayout(grp_rec)
        self.depth = QSpinBox()
        self.depth.setRange(1, 10000)
        self.depth.setValue(1)
        self.max_iter = QSpinBox()
        self.max_iter.setRange(0, 100000000)
        self.max_iter.setValue(0)
        self.max_iter.setSpecialValueText("Бесконечно (0)")
        self.sleep_ms = QSpinBox()
        self.sleep_ms.setRange(0, 60000)
        self.sleep_ms.setValue(0)

        self.initial = QComboBox()
        self.initial.addItems([
            "Случайное состояние",
            "Нулевое",
            "BOS embedding",
            "EOS embedding",
            "Среднее эмбеддингов",
            "Вектор из файла (.pt)",
            "Текстовый сид (однократно)",
        ])
        self.state_file_edit = QLineEdit("")
        state_file_row = QHBoxLayout()
        state_file_btn = QPushButton("Файл…")
        state_file_btn.clicked.connect(self._browse_state_file)
        state_file_row.addWidget(self.state_file_edit, 1)
        state_file_row.addWidget(state_file_btn)

        self.text_seed_edit = QLineEdit("")
        self.text_seed_edit.setPlaceholderText("Стартовый текст для Ollama или «Текстовый сид» HF")
        self.seed_source = QComboBox()
        self.seed_source.addItems(["Фиксированный", "os.urandom"])
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(42)
        self.init_scale = QDoubleSpinBox()
        self.init_scale.setRange(0.0, 10.0)
        self.init_scale.setDecimals(4)
        self.init_scale.setValue(0.0)
        self.init_scale.setSpecialValueText("Авто (std эмбеддингов)")

        self.seq_len = QSpinBox()
        self.seq_len.setRange(1, 512)
        self.seq_len.setValue(1)
        self.use_cache = QCheckBox("Сохранять KV-кэш / память DeltaNet и SSM (use_cache=True)")
        self.use_cache.setChecked(True)
        self.max_cache_len = QSpinBox()
        self.max_cache_len.setRange(0, 1000000)
        self.max_cache_len.setValue(0)
        self.max_cache_len.setSpecialValueText("Без сброса (0)")
        self.pos_policy = QComboBox()
        self.pos_policy.addItems(["Авто", "Инкремент (t)", "Фикс (0)", "Цикл (t mod L)"])
        self.pos_cycle_len = QSpinBox()
        self.pos_cycle_len.setRange(1, 131072)
        self.pos_cycle_len.setValue(4096)

        self.normalize = QComboBox()
        self.normalize.addItems(["Нет", "RMS_match_init", "L2_unit", "LayerNorm", "Clipping"])
        self.clip_val = QDoubleSpinBox()
        self.clip_val.setRange(0.1, 1000.0)
        self.clip_val.setValue(10.0)
        self.residual_alpha = QDoubleSpinBox()
        self.residual_alpha.setRange(0.01, 1.00)
        self.residual_alpha.setSingleStep(0.05)
        self.residual_alpha.setValue(1.00)
        self.noise_std = QDoubleSpinBox()
        self.noise_std.setRange(0.0, 5.0)
        self.noise_std.setDecimals(5)
        self.noise_std.setValue(0.0)
        self.noise_every = QSpinBox()
        self.noise_every.setRange(1, 100000)
        self.noise_every.setValue(1)

        self.warmup = QCheckBox("Прогрев перед запуском")
        self.deterministic = QCheckBox("Строгий детерминизм GPU (cuBLAS / cuDNN / math SDPA)")
        self.secure_wipe = QCheckBox("Занулять буферы состояний после остановки (после экспорта)")
        self.no_cuda_caching = QCheckBox("PYTORCH_NO_CUDA_MEMORY_CACHING=1")

        fm_rec.addRow("Глубина рекурсии / цикл (HF)", self.depth)
        fm_rec.addRow("Лимит проходов (авто-стоп)", self.max_iter)
        fm_rec.addRow("Пауза между шагами (мс)", self.sleep_ms)
        fm_rec.addRow("Начальное состояние (HF)", self.initial)
        fm_rec.addRow("Файл начального вектора", state_file_row)
        fm_rec.addRow("Текстовый сид", self.text_seed_edit)
        fm_rec.addRow("Источник seed", self.seed_source)
        fm_rec.addRow("Seed", self.seed)
        fm_rec.addRow("Масштаб случайного состояния", self.init_scale)
        fm_rec.addRow("Окно состояний (HF, без кэша)", self.seq_len)
        fm_rec.addRow("", self.use_cache)
        fm_rec.addRow("Сброс кэша каждые N шагов", self.max_cache_len)
        fm_rec.addRow("Политика position_ids", self.pos_policy)
        fm_rec.addRow("Длина цикла L", self.pos_cycle_len)
        fm_rec.addRow("Стабилизация / норма", self.normalize)
        fm_rec.addRow("Предел клиппинга", self.clip_val)
        fm_rec.addRow("Остаточное смешивание α", self.residual_alpha)
        fm_rec.addRow("Шум состояния (std)", self.noise_std)
        fm_rec.addRow("Инъекция шума каждые N шагов", self.noise_every)
        fm_rec.addRow("", self.warmup)
        fm_rec.addRow("", self.deterministic)
        fm_rec.addRow("", self.secure_wipe)
        fm_rec.addRow("", self.no_cuda_caching)
        tr_layout.addWidget(grp_rec)
        tr_layout.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(tab_rec), "Рекурсия и динамика")

        # --- TAB 4: METRICS & EXPORT ---
        tab_exp = QWidget()
        te_layout = QVBoxLayout(tab_exp)

        grp_iso = QGroupBox("Режим изоляции и внешние счётчики (в UI отключены по умолчанию)")
        iso_layout = QVBoxLayout(grp_iso)
        iso_form = QFormLayout()
        self.isolation_mode = QComboBox()
        self.isolation_mode.addItems([
            "Строго ненаблюдаемый (Blind Black-Box)",
            "Финальный снимок (Post-Hoc Only)",
            "Телеметрия траектории (Research)",
        ])
        self.sample_every = QSpinBox()
        self.sample_every.setRange(1, 100000)
        self.sample_every.setValue(10)
        iso_form.addRow("Режим наблюдения", self.isolation_mode)
        iso_form.addRow("Шаг телеметрии (CSV, Research)", self.sample_every)
        iso_layout.addLayout(iso_form)

        m_grid = QGridLayout()
        self.metric_iterations = QCheckBox("Счётчик проходов")
        self.metric_rate = QCheckBox("Циклов/сек")
        self.metric_runtime = QCheckBox("Время работы")
        self.metric_gpu = QCheckBox("Память GPU")
        m_grid.addWidget(self.metric_iterations, 0, 0)
        m_grid.addWidget(self.metric_rate, 0, 1)
        m_grid.addWidget(self.metric_runtime, 1, 0)
        m_grid.addWidget(self.metric_gpu, 1, 1)
        iso_layout.addLayout(m_grid)
        te_layout.addWidget(grp_iso)

        grp_exp = QGroupBox("Выгрузка контекста после паузы / остановки")
        exp_form = QFormLayout(grp_exp)
        exp_dir_row = QHBoxLayout()
        self.export_dir = QLineEdit(str(DEFAULT_EXPORT_DIR))
        exp_browse = QPushButton("Папка…")
        exp_browse.clicked.connect(self._browse_export_dir)
        exp_dir_row.addWidget(self.export_dir, 1)
        exp_dir_row.addWidget(exp_browse)
        exp_form.addRow("Папка экспорта", exp_dir_row)

        self.auto_export_stop = QCheckBox("Авто-экспорт при остановке")
        self.auto_export_stop.setChecked(True)
        self.export_on_pause = QCheckBox("Авто-экспорт при каждой паузе")
        self.export_states_pt = QCheckBox("Сохранять тензоры состояний (states_snapshot.pt)")
        self.export_states_pt.setChecked(True)
        self.export_cache_summary = QCheckBox("Сохранять сводку KV / рекуррентного кэша")
        self.export_cache_summary.setChecked(True)
        self.export_posthoc_tokens = QCheckBox("Пост-хок проекция top-k токенов через lm_head (HF)")
        self.posthoc_top_k = QSpinBox()
        self.posthoc_top_k.setRange(1, 50)
        self.posthoc_top_k.setValue(10)

        exp_form.addRow("", self.auto_export_stop)
        exp_form.addRow("", self.export_on_pause)
        exp_form.addRow("", self.export_states_pt)
        exp_form.addRow("", self.export_cache_summary)
        exp_form.addRow("", self.export_posthoc_tokens)
        exp_form.addRow("Top-k пост-хок токенов", self.posthoc_top_k)
        te_layout.addWidget(grp_exp)
        te_layout.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(tab_exp), "Метрики и экспорт")

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #10141d; color: #dce5f2; font-size: 13px; }
            QLabel#heading { color: #7dd3fc; font-size: 22px; font-weight: 800; letter-spacing: 2px; }
            QLabel#subtitle { color: #8192a8; padding-bottom: 4px; }
            QGroupBox { border: 1px solid #293548; border-radius: 9px; margin-top: 10px;
                        padding: 12px; font-weight: 700; color: #a5b4fc; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background: #192231; border: 1px solid #34445c;
                border-radius: 5px; padding: 6px; color: #e5edf8;
            }
            QPushButton { background: #263449; border: 1px solid #3b506b; border-radius: 7px;
                          padding: 9px 14px; font-weight: 700; }
            QPushButton:hover { background: #344966; }
            QPushButton:disabled { color: #68778b; background: #1a2230; }
            QPushButton#start { background: #14532d; border-color: #22c55e; color: #dcfce7; }
            QPushButton#stop { background: #7f1d1d; border-color: #ef4444; color: #fee2e2; }
            QLabel#status { font-size: 19px; font-weight: 800; color: #94a3b8; padding: 6px; }
            QLabel#infoKey { color: #7f91a8; }
            QLabel#infoValue { color: #67e8f9; font-weight: 700; }
            QLabel#note { color: #718198; font-size: 11px; padding: 4px; }
            QCheckBox { spacing: 7px; color: #cbd5e1; }
            QProgressBar {
                background: #192231; border: 1px solid #34445c; border-radius: 5px;
                text-align: center; color: #e5edf8; height: 22px;
            }
            QProgressBar::chunk { background: #0284c7; border-radius: 4px; }
            QTabWidget::pane { border: 1px solid #293548; border-radius: 7px; }
            QTabBar::tab { background: #192231; color: #94a3b8; padding: 8px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
            QTabBar::tab:selected { background: #263449; color: #7dd3fc; font-weight: 700; }
        """)

    def _is_ollama(self) -> bool:
        return self.backend_combo.currentIndex() == 1

    def _on_backend_changed(self):
        if self._is_ollama():
            self.dl_btn.setText("↓ Скачать (Ollama pull)")
            self.dl_info.setText("Режим Ollama")
        else:
            self.dl_btn.setText("↓ Скачать (HF)")
            self.dl_info.setText("Ожидание загрузки")

    def _apply_preset(self, idx: int):
        repo_id = self.preset_combo.itemData(idx)
        if repo_id:
            self.model_path.setText(repo_id)

    def _pick_ollama_model(self, name: str):
        if name:
            self.ollama_model.setText(name)

    def _refresh_ollama_models(self):
        url = f"{self.ollama_url.text().strip().rstrip('/')}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            names = [m.get("name", "") for m in (data.get("models") or []) if m.get("name")]
            self.ollama_list_combo.clear()
            self.ollama_list_combo.addItems(names)
            if names:
                self.dl_info.setText(f"Найдено моделей Ollama: {len(names)}")
            else:
                self.dl_info.setText("Моделей Ollama пока нет")
        except Exception as exc:
            QMessageBox.warning(self, "Ollama недоступен", f"Не удалось получить {url}:\n{exc}")

    def _browse_model(self):
        path = QFileDialog.getExistingDirectory(self, "Выберите каталог модели", str(HF_HUB_CACHE_DIR))
        if path:
            self.model_path.setText(path)

    def _browse_state_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите файл .pt", str(DEFAULT_EXPORT_DIR), "PyTorch (*.pt *.pth)")
        if path:
            self.state_file_edit.setText(path)

    def _browse_export_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Выберите папку для экспорта", str(APP_DIR))
        if path:
            self.export_dir.setText(path)

    def _start_download(self):
        if self.dl_worker and self.dl_worker.isRunning():
            return

        if self._is_ollama():
            model_name = self.ollama_model.text().strip()
            if not model_name:
                QMessageBox.information(self, "Ollama Pull", "Укажите имя модели Ollama на вкладке «Модель и загрузка».")
                return
            self.dl_bar.setValue(0)
            self.dl_info.setText("Подключение к Ollama…")
            self.dl_worker = OllamaPullWorker(
                base_url=self.ollama_url.text().strip() or "http://localhost:11434",
                model_name=model_name,
            )
            self.dl_worker.progress.connect(self._on_dl_progress)
            self.dl_worker.status.connect(self._set_status)
            self.dl_worker.completed.connect(self._on_ollama_dl_completed)
            self.dl_worker.failed.connect(self._on_dl_failed)
        else:
            repo_id = self.model_path.text().strip()
            if not repo_id or Path(repo_id).exists():
                QMessageBox.information(self, "Загрузка HF", "Укажите ID репозитория Hugging Face (например, Qwen/Qwen3.5-0.8B).")
                return
            self.dl_bar.setValue(0)
            self.dl_info.setText("Подключение…")
            self.dl_worker = HFDownloadWorker(
                repo_id=repo_id,
                revision=self.revision_edit.text().strip() or "main",
                token=self.hf_token.text().strip(),
                endpoint=self.hf_endpoint.text().strip(),
                disable_xet=self.disable_xet.isChecked(),
                cache_dir=self.cache_dir_edit.text().strip() or str(HF_HUB_CACHE_DIR),
            )
            self.dl_worker.progress.connect(self._on_dl_progress)
            self.dl_worker.status.connect(self._set_status)
            self.dl_worker.completed.connect(self._on_dl_completed)
            self.dl_worker.failed.connect(self._on_dl_failed)

        self.dl_btn.setEnabled(False)
        self.dl_cancel_btn.setEnabled(True)
        self.dl_worker.start()

    def _cancel_download(self):
        if self.dl_worker and self.dl_worker.isRunning():
            self.dl_worker.cancel()

    def _on_dl_progress(self, pct: int, dl_gb: float, total_gb: float, speed_text: str):
        self.dl_bar.setValue(pct)
        if total_gb > 0:
            self.dl_info.setText(f"{dl_gb:.2f} / {total_gb:.2f} GiB • {speed_text}")
        else:
            self.dl_info.setText(f"{dl_gb:.2f} GiB • {speed_text}")

    def _on_dl_completed(self, local_path: str):
        self.dl_btn.setEnabled(True)
        self.dl_cancel_btn.setEnabled(False)
        self.model_path.setText(local_path)
        self.local_only.setChecked(True)
        QMessageBox.information(self, "Загрузка завершена", f"Модель сохранена в папке программы:\n{local_path}")

    def _on_ollama_dl_completed(self, model_name: str):
        self.dl_btn.setEnabled(True)
        self.dl_cancel_btn.setEnabled(False)
        self._refresh_ollama_models()
        QMessageBox.information(self, "Ollama: готово", f"Модель {model_name} загружена.")

    def _on_dl_failed(self, message: str):
        self.dl_btn.setEnabled(True)
        self.dl_cancel_btn.setEnabled(False)
        self.dl_info.setText("Прервано / ошибка")
        if "отменена" not in message.lower():
            QMessageBox.critical(self, "Ошибка загрузки", message)

    def _collect_settings(self) -> dict:
        return {
            "backend": "ollama" if self._is_ollama() else "huggingface",
            "model_path": self.model_path.text().strip(),
            "loader": self.loader_combo.currentText(),
            "revision": self.revision_edit.text().strip() or "main",
            "cache_dir": self.cache_dir_edit.text().strip() or str(HF_HUB_CACHE_DIR),
            "local_files_only": self.local_only.isChecked(),
            "trust_remote_code": self.trust.isChecked(),
            "low_cpu_mem_usage": self.low_cpu.isChecked(),
            "use_kernels": self.use_kernels.isChecked(),
            "device": self.device.currentText(),
            "device_map": self.device_map.currentText(),
            "dtype": self.dtype.currentText(),
            "quantization": self.quantization.currentText(),
            "bnb_double_quant": self.bnb_double_quant.isChecked(),
            "attention": self.attention.currentText(),
            "fp32_precision": self.fp32_precision.currentText(),
            "torch_compile": self.torch_compile.currentText(),
            "disable_xet": self.disable_xet.isChecked(),
            "hf_endpoint": self.hf_endpoint.text().strip(),
            "hf_token": self.hf_token.text().strip(),
            "ollama_url": self.ollama_url.text().strip() or "http://localhost:11434",
            "ollama_model": self.ollama_model.text().strip(),
            "ollama_endpoint": self.ollama_endpoint.currentText(),
            "ollama_system_prompt": self.ollama_system.text(),
            "ollama_num_ctx": self.ollama_num_ctx.value(),
            "ollama_num_predict": self.ollama_num_predict.value(),
            "ollama_temperature": self.ollama_temp.value(),
            "ollama_top_p": self.ollama_top_p.value(),
            "ollama_top_k": self.ollama_top_k.value(),
            "ollama_repeat_penalty": self.ollama_repeat_penalty.value(),
            "ollama_keep_alive": self.ollama_keep_alive.text().strip() or "5m",
            "ollama_history_turns": self.ollama_history_turns.value(),
            "ollama_raw": self.ollama_raw.isChecked(),
            "depth": self.depth.value(),
            "max_iterations": self.max_iter.value(),
            "sleep_ms": self.sleep_ms.value(),
            "initial_state": self.initial.currentText(),
            "state_file_path": self.state_file_edit.text().strip(),
            "text_seed": self.text_seed_edit.text(),
            "seed_source": self.seed_source.currentText(),
            "seed": self.seed.value(),
            "init_scale": self.init_scale.value(),
            "seq_len": self.seq_len.value(),
            "use_cache": self.use_cache.isChecked(),
            "max_cache_len": self.max_cache_len.value(),
            "position_policy": self.pos_policy.currentText(),
            "pos_cycle_len": self.pos_cycle_len.value(),
            "normalize": self.normalize.currentText(),
            "clip_val": self.clip_val.value(),
            "residual_alpha": self.residual_alpha.value(),
            "noise_std": self.noise_std.value(),
            "noise_every": self.noise_every.value(),
            "warmup": self.warmup.isChecked(),
            "deterministic": self.deterministic.isChecked(),
            "secure_wipe": self.secure_wipe.isChecked(),
            "no_cuda_caching": self.no_cuda_caching.isChecked(),
            "isolation_mode": self.isolation_mode.currentText(),
            "sample_every": self.sample_every.value(),
            "show_iterations": self.metric_iterations.isChecked(),
            "show_rate": self.metric_rate.isChecked(),
            "show_runtime": self.metric_runtime.isChecked(),
            "show_gpu": self.metric_gpu.isChecked(),
            "export_dir": self.export_dir.text().strip() or str(DEFAULT_EXPORT_DIR),
            "auto_export_on_stop": self.auto_export_stop.isChecked(),
            "export_on_pause": self.export_on_pause.isChecked(),
            "export_states_pt": self.export_states_pt.isChecked(),
            "export_cache_summary": self.export_cache_summary.isChecked(),
            "export_posthoc_tokens": self.export_posthoc_tokens.isChecked(),
            "posthoc_top_k": self.posthoc_top_k.value(),
        }

    def _start(self):
        if self.worker and self.worker.isRunning():
            return
        for label in self.info_labels.values():
            label.setText("—")

        settings = self._collect_settings()
        if settings["backend"] == "ollama":
            self.worker = OllamaRecursionWorker(settings)
        else:
            self.worker = RecursionWorker(settings)

        self.worker.status.connect(self._set_status)
        self.worker.info.connect(self._set_info)
        self.worker.exported.connect(self._on_exported)
        self.worker.failed.connect(self._failed)
        self.worker.finished_cleanly.connect(self._finished)

        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("⏸  ПАУЗА")
        self.export_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Подготовка…")
        self.status_label.setStyleSheet("color: #eab308;")
        self.worker.start()

    def _toggle_pause(self):
        if self.worker and self.worker.isRunning():
            paused = self.worker.toggle_pause()
            self.pause_btn.setText("▶  ПРОДОЛЖИТЬ" if paused else "⏸  ПАУЗА")

    def _manual_export(self):
        if self.worker and self.worker.isRunning():
            self.worker.request_export("manual")
            self.info_labels["Статус экспорта"].setText("Запрошено…")

    def _stop(self):
        if self.worker and self.worker.isRunning():
            self.status_label.setText("Остановка…")
            self.status_label.setStyleSheet("color: #f59e0b;")
            self.worker.stop()

    def _set_status(self, message: str, color: str):
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"color: {color};")

    def _set_info(self, key: str, value: str):
        if key in self.info_labels:
            self.info_labels[key].setText(value)

    def _on_exported(self, path: str):
        self.info_labels["Статус экспорта"].setText(Path(path).name)

    def _failed(self, message: str):
        self.status_label.setText("Ошибка")
        self.status_label.setStyleSheet("color: #f87171;")
        QMessageBox.critical(self, "Ошибка запуска", message)

    def _finished(self):
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("⏸  ПАУЗА")
        self.export_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

    def closeEvent(self, event):
        if self.dl_worker and self.dl_worker.isRunning():
            self.dl_worker.cancel()
            self.dl_worker.wait(3000)
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
