#!/usr/bin/env python3
"""Multi-host wish list orchestrator for training, evaluation, data gen, and sync."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_MODEL = "transformer+dense_mix_e3nn_4_correct"
VALID_RHOS = {"dft", "dft_d3bj", "dft_d3bj_1", "zmp", "zmp_vv10", "dft_scf_vv10", "dft_post_vv10"}
VALID_DATASETS = {"gmtkn55-diet100", "gmtkn55"}
VALID_TEST_MODES = {"scf", "scf-vv10", "post-scf"}
VALID_GEN_MODES = {"cpu", "gpu"}
VALID_SYNC_KINDS = {"full", "checkpoint", "validate", "data"}
VALID_SCHEDULERS = {"direct", "slurm", "cpu"}
FORBIDDEN_ENV_KEYS = {
    "RHO_INPUT",
    "SPLIT_CONFIG",
    "SEED",
    "EPOCH",
    "MODEL",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "LOAD_MODEL_ARGS",
}
ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
SPLIT_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.json$")
MODEL_RE = re.compile(r"^[a-zA-Z0-9_+.-]+$")
ENV_PAIR_RE = re.compile(r"^([A-Z][A-Z0-9_]*)=([a-zA-Z0-9_.+:/-]+)$")
EPOCH_RE = re.compile(r"^([0-9]+|latest)$")
POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
NONNEG_INT_RE = re.compile(r"^[0-9]+$")
BASIS_ARGS = "def2-QZVP(D)"

TEST_MODE_SPECS: Dict[str, Tuple[str, str, str, str]] = {
    "scf": (
        "test/test_diet100_scf.bash",
        "scripts/calculator/calculator_diet100_scf.bash",
        "",
        "scf_d3bj_ene",
    ),
    "scf-vv10": (
        "test/test_diet100_scf_vv10.bash",
        "scripts/calculator/calculator_diet100_scf_vv10.bash",
        "-vv10",
        "scf_d3bj_ene",
    ),
    "post-scf": (
        "test/test_diet100_post_scf.bash",
        "scripts/calculator/calculator_diet100_post_scf.bash",
        "-post-b3lyp",
        "scf_d3bj_ene",
    ),
}


@dataclasses.dataclass
class HostConfig:
    name: str
    ssh_target: Optional[str]
    repo_dir: str
    scheduler: str
    gpu_priority: List[int] = dataclasses.field(default_factory=list)
    fair_share_gpus: int = 4
    max_gpus: int = 6
    idle_max_util: int = 5
    idle_max_mem_mib: int = 512
    partition: str = "gpu"
    cpus_per_task: int = 8
    max_jobs: int = 1
    auto_git_pull: bool = True


@dataclasses.dataclass
class Config:
    central_host: str
    poll_seconds: int
    ssh_connect_timeout: int
    ssh_control_persist: int
    post_train_preferred_epoch: int
    hosts: Dict[str, HostConfig]


@dataclasses.dataclass
class HostStatus:
    name: str
    scheduler: str
    reachable: bool
    error: str = ""
    my_gpu_count: int = 0
    available_gpus: List[int] = dataclasses.field(default_factory=list)
    min_idle: Optional[int] = None
    active_jobs: int = 0
    max_jobs: int = 0
    eligible: bool = False


@dataclasses.dataclass
class TrainJob:
    id: str
    hosts: List[str]
    rho: str
    split: str
    seed: int
    epoch: int
    test_modes: List[str]
    model: str = DEFAULT_MODEL
    env_overrides: Dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class TestJob:
    id: str
    hosts: List[str]
    run: str
    epoch: str
    dataset: str
    modes: List[str]


@dataclasses.dataclass
class GenJob:
    id: str
    hosts: List[str]
    config: str
    mp_total: int
    mode: str
    sync_to: List[str]


@dataclasses.dataclass
class SyncJob:
    id: str
    kind: str
    src: str
    dst: List[str]
    target: str


@dataclasses.dataclass
class Wishlist:
    train_jobs: List[TrainJob]
    test_jobs: List[TestJob]
    gen_jobs: List[GenJob]
    sync_jobs: List[SyncJob]


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def log_msg(msg: str) -> None:
    print(f"{now_iso()} {msg}", flush=True)


def remote_cd(repo_dir: str) -> str:
    if repo_dir == "~":
        return 'cd "$HOME"'
    if repo_dir.startswith("~/"):
        return f'cd "$HOME/{repo_dir[2:]}"'
    return f"cd {shlex.quote(repo_dir)}"


def rsync_endpoint(host: HostConfig, rel_path: str) -> str:
    base = host.repo_dir
    if base.startswith("~/"):
        base = base[2:]
    elif base == "~":
        base = ""
    base = base.rstrip("/")
    rel = rel_path.lstrip("/")
    joined = f"{base}/{rel}" if base else rel
    return f"{host.ssh_target}:{joined}"


def compute_direct_eligibility(
    my_gpu_count: int,
    available_count: int,
    fair_share_gpus: int,
    max_gpus: int,
) -> Tuple[bool, Optional[int]]:
    if my_gpu_count >= max_gpus:
        return False, None
    min_idle = 1 if (my_gpu_count + 1 <= fair_share_gpus) else 2
    return available_count >= min_idle, min_idle


def calculator_script_for(dataset: str, mode: str) -> str:
    if dataset == "gmtkn55":
        return "scripts/calculator/calculator.bash"
    return TEST_MODE_SPECS[mode][1]


def test_load_spec(run_name: str, epoch: str, mode: str) -> Tuple[str, str, str, str]:
    diet_script, _, suffix, energy_col = TEST_MODE_SPECS[mode]
    model_load = f"{run_name}{suffix}"
    if mode == "scf":
        load_args = f"--load {run_name} --load_epoch {epoch}"
    elif mode == "scf-vv10":
        load_args = f"--load {run_name} --load_epoch {epoch} --baseline b3lyp-vv10"
    else:
        load_args = f"--load {run_name} --load_epoch {epoch} --test_mode post-b3lyp"
    return diet_script, load_args, model_load, energy_col


def load_hosts_config(path: Path) -> Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("hosts"), dict) or not raw["hosts"]:
        raise ValueError(f"Invalid hosts config: {path}")
    hosts: Dict[str, HostConfig] = {}
    for name, cfg in raw["hosts"].items():
        if not ID_RE.match(name):
            raise ValueError(f"Invalid host name: {name}")
        sched = cfg.get("scheduler", "direct")
        if sched not in VALID_SCHEDULERS:
            raise ValueError(f"Invalid scheduler '{sched}' for host '{name}'")
        hc = HostConfig(
            name=name,
            ssh_target=cfg.get("ssh_target", name),
            repo_dir=str(cfg.get("repo_dir", "~/workspace/cc2cc_test5")),
            scheduler=sched,
            gpu_priority=[int(g) for g in cfg.get("gpu_priority", [0, 1, 2, 3, 4, 5, 6, 7])],
            fair_share_gpus=int(cfg.get("fair_share_gpus", 4)),
            max_gpus=int(cfg.get("max_gpus", 6)),
            idle_max_util=int(cfg.get("idle_max_util", 5)),
            idle_max_mem_mib=int(cfg.get("idle_max_mem_mib", 512)),
            partition=str(cfg.get("partition", "gpu")),
            cpus_per_task=int(cfg.get("cpus_per_task", 8)),
            max_jobs=int(cfg.get("max_jobs", 1)),
            auto_git_pull=bool(cfg.get("auto_git_pull", True)),
        )
        if hc.fair_share_gpus < 0 or hc.max_gpus < 1 or hc.max_jobs < 1:
            raise ValueError(f"Invalid numeric limits for host '{name}'")
        hosts[name] = hc
    central = str(raw.get("central_host", next(iter(hosts))))
    if central not in hosts:
        raise ValueError(f"central_host '{central}' not found in hosts")
    return Config(
        central_host=central,
        poll_seconds=int(raw.get("poll_seconds", 60)),
        ssh_connect_timeout=int(raw.get("ssh_connect_timeout", 8)),
        ssh_control_persist=int(raw.get("ssh_control_persist", 600)),
        post_train_preferred_epoch=int(raw.get("post_train_preferred_epoch", 2395)),
        hosts=hosts,
    )


def _split_csv(spec: str) -> List[str]:
    return [part.strip() for part in spec.split(",") if part.strip()]


def _validate_hosts_list(spec: str, valid_hosts: Set[str], row: str) -> List[str]:
    parts = _split_csv(spec)
    if not parts:
        raise ValueError(f"Empty hosts list: {row}")
    seen: Set[str] = set()
    out: List[str] = []
    for h in parts:
        if h not in valid_hosts:
            raise ValueError(f"Unknown host '{h}': {row}")
        if h in seen:
            raise ValueError(f"Duplicate host '{h}': {row}")
        seen.add(h)
        out.append(h)
    return out


def _validate_modes(spec: str, allow_none: bool, row: str) -> List[str]:
    val = spec.strip()
    if not val:
        return ["scf-vv10"]
    if allow_none and val == "none":
        return []
    parts = _split_csv(val)
    if not parts:
        raise ValueError(f"Invalid test mode '{spec}': {row}")
    seen: Set[str] = set()
    for m in parts:
        if m not in VALID_TEST_MODES:
            raise ValueError(f"Invalid test mode '{m}': {row}")
        if m in seen:
            raise ValueError(f"Duplicate test mode '{m}': {row}")
        seen.add(m)
    return parts


def _parse_env_overrides(spec: str, row: str) -> Dict[str, str]:
    val = spec.strip()
    if not val or val == "-":
        return {}
    out: Dict[str, str] = {}
    for item in _split_csv(val):
        m = ENV_PAIR_RE.match(item)
        if not m:
            raise ValueError(f"Invalid env override '{item}': {row}")
        key, v = m.group(1), m.group(2)
        if key in FORBIDDEN_ENV_KEYS:
            raise ValueError(f"Forbidden env override '{key}': {row}")
        if key in out:
            raise ValueError(f"Duplicate env override '{key}': {row}")
        out[key] = v
    return out


def _format_env_overrides(env: Dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in env.items())


def parse_wishlist(path: Path, valid_hosts: Set[str]) -> Wishlist:
    train_jobs: List[TrainJob] = []
    test_jobs: List[TestJob] = []
    gen_jobs: List[GenJob] = []
    sync_jobs: List[SyncJob] = []
    seen_ids: Set[str] = set()
    in_fence = False
    table_kind: Optional[str] = None

    for raw_row in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s*```", raw_row):
            in_fence = not in_fence
            continue
        if in_fence or not re.match(r"^\s*\|", raw_row):
            continue
        if re.match(r"^\s*\|[\s:|-]+\|?\s*$", raw_row):
            continue
        inner = raw_row.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        cells = [c.strip() for c in inner.split("|")]
        if cells and cells[0] == "id":
            col1 = cells[1] if len(cells) > 1 else ""
            if col1 == "hosts" and len(cells) >= 3:
                col2 = cells[2]
                if col2 == "rho":
                    table_kind = "train"
                    continue
                if col2 == "run":
                    table_kind = "test"
                    continue
                if col2 == "config":
                    table_kind = "gen"
                    continue
            if col1 == "kind":
                table_kind = "sync"
                continue
            raise ValueError(f"Unknown wish list table header: {raw_row}")
        if table_kind is None:
            raise ValueError(f"Wish list row appeared before a valid header: {raw_row}")

        jid = cells[0]
        if not ID_RE.match(jid):
            raise ValueError(f"Invalid job ID '{jid}': {raw_row}")
        if jid in seen_ids:
            raise ValueError(f"Duplicate wish list ID: {jid}")
        seen_ids.add(jid)

        if table_kind == "train":
            if not (6 <= len(cells) <= 9):
                raise ValueError(f"Invalid Train Jobs row (expected 6-9 cols): {raw_row}")
            hosts = _validate_hosts_list(cells[1], valid_hosts, raw_row)
            rho, split, seed_s, epoch_s = cells[2], cells[3], cells[4], cells[5]
            test_spec = cells[6] if len(cells) >= 7 else ""
            model = cells[7] if len(cells) >= 8 and cells[7] and cells[7] != "-" else DEFAULT_MODEL
            env_overrides = _parse_env_overrides(cells[8], raw_row) if len(cells) >= 9 else {}
            if rho not in VALID_RHOS or not SPLIT_RE.match(split):
                raise ValueError(f"Invalid rho or split: {raw_row}")
            if not NONNEG_INT_RE.match(seed_s) or not POS_INT_RE.match(epoch_s):
                raise ValueError(f"Invalid seed or epoch: {raw_row}")
            if not MODEL_RE.match(model):
                raise ValueError(f"Invalid model '{model}': {raw_row}")
            test_modes = _validate_modes(test_spec, allow_none=True, row=raw_row)
            train_jobs.append(
                TrainJob(jid, hosts, rho, split, int(seed_s), int(epoch_s), test_modes, model, env_overrides)
            )
        elif table_kind == "test":
            if not (5 <= len(cells) <= 6):
                raise ValueError(f"Invalid Test Jobs row (expected 5-6 cols): {raw_row}")
            hosts = _validate_hosts_list(cells[1], valid_hosts, raw_row)
            run_name, epoch_s, dataset = cells[2], cells[3], cells[4]
            mode_spec = cells[5] if len(cells) >= 6 else ""
            if not ID_RE.match(run_name) or not EPOCH_RE.match(epoch_s) or dataset not in VALID_DATASETS:
                raise ValueError(f"Invalid Test Jobs row: {raw_row}")
            modes = _validate_modes(mode_spec, allow_none=False, row=raw_row)
            test_jobs.append(TestJob(jid, hosts, run_name, epoch_s, dataset, modes))
        elif table_kind == "gen":
            if not (3 <= len(cells) <= 6):
                raise ValueError(f"Invalid Gen Jobs row (expected 3-6 cols): {raw_row}")
            hosts = _validate_hosts_list(cells[1], valid_hosts, raw_row)
            config_name = cells[2]
            mp_s = cells[3] if len(cells) >= 4 and cells[3] else "3"
            mode = cells[4] if len(cells) >= 5 and cells[4] else "cpu"
            sync_raw = cells[5] if len(cells) >= 6 else ""
            if not SPLIT_RE.match(config_name) or not POS_INT_RE.match(mp_s) or mode not in VALID_GEN_MODES:
                raise ValueError(f"Invalid Gen Jobs row: {raw_row}")
            sync_to: List[str] = []
            if sync_raw and sync_raw not in {"none", "-"}:
                sync_to = _validate_hosts_list(sync_raw, valid_hosts, raw_row)
            gen_jobs.append(GenJob(jid, hosts, config_name, int(mp_s), mode, sync_to))
        elif table_kind == "sync":
            if len(cells) != 5:
                raise ValueError(f"Invalid Sync Jobs row (expected 5 cols): {raw_row}")
            kind, src, dst_raw, target = cells[1], cells[2], cells[3], cells[4]
            if kind not in VALID_SYNC_KINDS or src not in valid_hosts:
                raise ValueError(f"Invalid Sync Jobs kind or src: {raw_row}")
            dst: List[str] = []
            if kind != "full":
                dst = _validate_hosts_list(dst_raw, valid_hosts, raw_row)
            elif dst_raw and dst_raw != "-":
                dst = _validate_hosts_list(dst_raw, valid_hosts, raw_row)
            sync_jobs.append(SyncJob(jid, kind, src, dst, "" if target == "-" else target))

    return Wishlist(train_jobs, test_jobs, gen_jobs, sync_jobs)


class HostRunner:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        # Keep OpenSSH ControlPath short for Unix domain socket 108-byte limit.
        self.ctl_dir = Path(f"/tmp/cc2cc-wl-ssh-{os.getuid()}")
        self.ctl_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._pulled_this_poll: Dict[str, bool] = {}

    def begin_poll(self) -> None:
        self._pulled_this_poll.clear()

    def run(
        self,
        host: HostConfig,
        script: str,
        timeout: int = 30,
        use_repo: bool = True,
    ) -> subprocess.CompletedProcess:
        cmd_body = f"set -eo pipefail\n{remote_cd(host.repo_dir)}\n{script}" if use_repo else f"set -eo pipefail\n{script}"
        if not host.ssh_target or host.ssh_target == "local":
            return subprocess.run(
                ["bash", "-lc", cmd_body],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
        ssh_cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={self.cfg.ssh_connect_timeout}",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={self.ctl_dir}/%C",
            "-o", f"ControlPersist={self.cfg.ssh_control_persist}",
            host.ssh_target,
            f"bash -s <<'__CC2CC_WL_EOF__'\n{cmd_body}\n__CC2CC_WL_EOF__",
        ]
        return subprocess.run(
            ssh_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

    def git_pull_ff(self, host: HostConfig) -> bool:
        if not host.auto_git_pull:
            return True
        if host.name in self._pulled_this_poll:
            return self._pulled_this_poll[host.name]
        try:
            res = self.run(host, "git pull --ff-only", timeout=60)
        except Exception as exc:
            log_msg(f"[{host.name}] git pull --ff-only failed: {exc}")
            self._pulled_this_poll[host.name] = False
            return False
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip().splitlines()
            tail = err[-1] if err else f"exit {res.returncode}"
            log_msg(f"[{host.name}] git pull --ff-only failed ({tail}); skipping dispatch this poll")
            self._pulled_this_poll[host.name] = False
            return False
        self._pulled_this_poll[host.name] = True
        return True


def probe_host(runner: HostRunner, host: HostConfig) -> HostStatus:
    if host.scheduler == "direct":
        probe_script = (
            "echo __DEVICES__\n"
            "nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits\n"
            "echo __APPS__\n"
            "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits\n"
            "echo __PIDS__\n"
            'ps -u "$UID" -o pid=\n'
            "echo __RESERVED__\n"
            "ps -u \"$UID\" -o args= | awk '/[d]irect_run_per_gpu.py/ { for (i=1; i<NF; i++) if ($i==\"--gpus\") print $(i+1) }'\n"
            "echo __LOCKS__\n"
            "for f in log/gpu-*.lock; do\n"
            '  [ -e "$f" ] || continue\n'
            '  if ! flock -n "$f" true 2>/dev/null; then printf "%s\\n" "$f"; fi\n'
            "done\n"
        )
        try:
            res = runner.run(host, probe_script, timeout=20)
        except Exception as exc:
            return HostStatus(host.name, host.scheduler, reachable=False, error=str(exc))
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip().splitlines()
            return HostStatus(host.name, host.scheduler, reachable=False, error=err[-1] if err else f"rc={res.returncode}")
        return _parse_direct_probe(host, res.stdout)

    if host.scheduler == "slurm":
        probe_script = 'squeue -u "$USER" -h -o "%i %t %j"'
        try:
            res = runner.run(host, probe_script, timeout=20)
        except Exception as exc:
            return HostStatus(host.name, host.scheduler, reachable=False, error=str(exc))
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip().splitlines()
            return HostStatus(host.name, host.scheduler, reachable=False, error=err[-1] if err else f"rc={res.returncode}")
        active = len([ln for ln in res.stdout.splitlines() if ln.strip()])
        return HostStatus(
            host.name,
            host.scheduler,
            reachable=True,
            active_jobs=active,
            max_jobs=host.max_jobs,
            eligible=active < host.max_jobs,
        )

    probe_script = 'ps -u "$USER" -o args= | grep -E "direct_run_per_gpu\\.py.*gen_data|gen_data\\.py" | grep -v grep | wc -l'
    try:
        res = runner.run(host, probe_script, timeout=20)
    except Exception as exc:
        return HostStatus(host.name, host.scheduler, reachable=False, error=str(exc))
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        return HostStatus(host.name, host.scheduler, reachable=False, error=err[-1] if err else f"rc={res.returncode}")
    # Count active launcher or standalone gen_data sessions (at least 1 if any match).
    try:
        matched = int(res.stdout.strip().splitlines()[-1])
    except Exception:
        matched = 0
    active = 1 if matched > 0 else 0
    return HostStatus(
        host.name,
        host.scheduler,
        reachable=True,
        active_jobs=active,
        max_jobs=host.max_jobs,
        eligible=active < host.max_jobs,
    )


def _parse_direct_probe(host: HostConfig, out: str) -> HostStatus:
    sections: Dict[str, List[str]] = {}
    cur = ""
    for line in out.splitlines():
        s = line.strip()
        if s in {"__DEVICES__", "__APPS__", "__PIDS__", "__RESERVED__", "__LOCKS__"}:
            cur = s
            sections[cur] = []
        elif cur and s:
            sections[cur].append(s)

    my_pids: Set[str] = {p for p in sections.get("__PIDS__", []) if p.isdigit()}
    busy_uuids: Set[str] = set()
    my_app_uuids: Set[str] = set()
    for line in sections.get("__APPS__", []):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            busy_uuids.add(parts[0])
            if parts[1] in my_pids:
                my_app_uuids.add(parts[0])

    reserved_tokens: Set[str] = set()
    for line in sections.get("__RESERVED__", []):
        for tok in line.split(","):
            tok = tok.strip()
            if tok:
                reserved_tokens.add(tok)

    locked_tokens: Set[str] = set()
    for line in sections.get("__LOCKS__", []):
        name = Path(line).name
        if name.startswith("gpu-") and name.endswith(".lock"):
            locked_tokens.add(name[4:-5])

    my_gpus: Set[int] = set()
    idle_gpus: Set[int] = set()
    for line in sections.get("__DEVICES__", []):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpu_idx = int(parts[0])
            mem_used = int(parts[2])
            util = int(parts[3])
        except ValueError:
            continue
        uuid = parts[1]
        is_reserved = str(gpu_idx) in reserved_tokens or uuid in reserved_tokens
        is_locked = str(gpu_idx) in locked_tokens or uuid in locked_tokens
        if uuid in my_app_uuids or is_reserved or is_locked:
            my_gpus.add(gpu_idx)
        if (
            util <= host.idle_max_util
            and mem_used < host.idle_max_mem_mib
            and uuid not in busy_uuids
            and not is_reserved
            and not is_locked
        ):
            idle_gpus.add(gpu_idx)

    ordered = [g for g in host.gpu_priority if g in idle_gpus]
    for g in sorted(idle_gpus):
        if g not in ordered:
            ordered.append(g)

    my_count = len(my_gpus)
    eligible, min_idle = compute_direct_eligibility(my_count, len(ordered), host.fair_share_gpus, host.max_gpus)
    return HostStatus(
        host.name,
        host.scheduler,
        reachable=True,
        my_gpu_count=my_count,
        available_gpus=ordered,
        min_idle=min_idle,
        max_jobs=host.max_gpus,
        eligible=eligible,
    )


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_run_receipt(queue: Path, jid: str) -> Optional[Dict[str, Any]]:
    rec = read_json(queue / f"{jid}.run.json")
    if rec:
        return rec
    legacy = queue / f"{jid}.run"
    if legacy.is_file():
        parts = legacy.read_text(encoding="utf-8").strip().split()
        if parts:
            gpu = parts[1].split("=", 1)[1] if len(parts) > 1 and parts[1].startswith("GPU=") else ""
            return {
                "id": jid,
                "host": "dgx1",
                "run_name": parts[0],
                "gpu": gpu,
                "rho": parts[3] if len(parts) > 3 else "",
                "split": parts[4] if len(parts) > 4 else "",
                "seed": parts[5] if len(parts) > 5 else "",
                "epoch": parts[6] if len(parts) > 6 else "",
                "env": _parse_env_overrides(parts[7], legacy.name) if len(parts) > 7 and parts[7] != "-" else {},
                "legacy": True,
            }
    return None


def find_run_receipt_by_name(queue: Path, run_name: str) -> Optional[Dict[str, Any]]:
    for path in sorted(queue.glob("*.run.json")):
        rec = read_json(path)
        if rec and rec.get("run_name") == run_name:
            return rec
    for path in sorted(queue.glob("*.run")):
        jid = path.stem
        rec = read_run_receipt(queue, jid)
        if rec and rec.get("run_name") == run_name:
            return rec
    return None


def has_test_receipt(queue: Path, jid: str, mode: str) -> bool:
    return (queue / f"{jid}.test.{mode}.json").is_file() or (queue / f"{jid}.test.{mode}").is_file()


def read_test_receipt(queue: Path, jid: str, mode: str) -> Optional[Dict[str, Any]]:
    return read_json(queue / f"{jid}.test.{mode}.json")


def calculator_note(queue: Path, jid: str, run_name: str) -> str:
    rec = read_run_receipt(queue, jid) or find_run_receipt_by_name(queue, run_name)
    if rec and rec.get("rho") and rec.get("split") and str(rec.get("seed", "")) != "":
        split_stem = str(rec["split"])
        if split_stem.endswith(".json"):
            split_stem = split_stem[:-5]
        env = rec.get("env")
        if isinstance(env, dict) and env:
            return f"{rec['rho']} {split_stem} seed {rec['seed']} {_format_env_overrides(env)}"
        return f"{rec['rho']} {split_stem} seed {rec['seed']}"
    return jid


def remote_check_train_done(
    runner: HostRunner,
    host: HostConfig,
    run_name: str,
    preferred_epoch: int,
) -> Optional[str]:
    pid = run_name[5:] if run_name.startswith("atom-") else run_name
    script = (
        f'train_log={shlex.quote(f"log/train-{pid}.log")}\n'
        f'ckpt_dir={shlex.quote(f"checkpoints/checkpoint_{run_name}")}\n'
        f'pref={preferred_epoch}\n'
        '[[ -f "$train_log" ]] || { echo NOT_DONE; exit 0; }\n'
        'tail -n 5 "$train_log" | grep -qx "DONE" || { echo NOT_DONE; exit 0; }\n'
        'if [[ -f "$ckpt_dir/${pref}.pth" ]]; then echo "$pref"; exit 0; fi\n'
        'best=""\n'
        'for p in "$ckpt_dir"/*.pth; do\n'
        '  [[ -e "$p" ]] || continue\n'
        '  ep="${p##*/}"; ep="${ep%.pth}"\n'
        '  [[ $ep =~ ^[0-9]+$ ]] || continue\n'
        '  if [[ -z $best ]] || ((10#$ep > 10#$best)); then best=$ep; fi\n'
        'done\n'
        'if [[ -n $best ]]; then echo "$best"; else echo NOT_DONE; fi\n'
    )
    try:
        res = runner.run(host, script, timeout=20)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    out = res.stdout.strip().splitlines()
    if not out or out[-1] == "NOT_DONE":
        return None
    return out[-1]


def remote_resolve_slurm_run(runner: HostRunner, host: HostConfig, jid: str, job_id: str) -> Optional[str]:
    script = (
        f'for f in log/slurm-wl-{shlex.quote(jid)}-{shlex.quote(job_id)}.out; do\n'
        '  [[ -f "$f" ]] || continue\n'
        '  grep -oE "Starting train script with PID [0-9]+" "$f" | tail -n 1 | awk "{print \\$NF}"\n'
        'done\n'
    )
    try:
        res = runner.run(host, script, timeout=20)
    except Exception:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().isdigit()]
    return f"atom-{lines[-1]}" if lines else None


def remote_checkpoint_exists(runner: HostRunner, host: HostConfig, run_name: str, epoch: str) -> Optional[str]:
    if epoch == "latest":
        script = (
            f'ckpt_dir={shlex.quote(f"checkpoints/checkpoint_{run_name}")}\n'
            'best=""\n'
            'for p in "$ckpt_dir"/*.pth; do\n'
            '  [[ -e "$p" ]] || continue\n'
            '  ep="${p##*/}"; ep="${ep%.pth}"\n'
            '  [[ $ep =~ ^[0-9]+$ ]] || continue\n'
            '  if [[ -z $best ]] || ((10#$ep > 10#$best)); then best=$ep; fi\n'
            'done\n'
            '[[ -n $best ]] && echo "$best" || exit 1\n'
        )
    else:
        script = f'[[ -f {shlex.quote(f"checkpoints/checkpoint_{run_name}/{epoch}.pth")} ]] && echo {shlex.quote(epoch)}'
    try:
        res = runner.run(host, script, timeout=20)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return lines[-1] if lines else None


def submit_train(
    runner: HostRunner,
    host: HostConfig,
    status: HostStatus,
    job: TrainJob,
    queue: Path,
) -> bool:
    if not runner.git_pull_ff(host):
        return False
    check = runner.run(host, f"[[ -f {shlex.quote(f'configs/{job.split}')} ]]", timeout=15)
    if check.returncode != 0:
        log_msg(f"[{host.name}] Missing configs/{job.split} for {job.id}; skipping")
        return False

    env_exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in job.env_overrides.items())
    env_line = f"export {env_exports}\n" if env_exports else ""
    env_inline = f"{env_exports} " if env_exports else ""

    if host.scheduler == "direct":
        gpu = status.available_gpus[0]
        script = (
            f'export RHO_INPUT={shlex.quote(job.rho)} SPLIT_CONFIG={shlex.quote(job.split)} '
            f'SEED={job.seed} EPOCH={job.epoch} MODEL={shlex.quote(job.model)}\n'
            f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}\n'
            'export IF_ZMP_RESPONSE=0 IF_ZMP_OV=0 MOL0_NEUTRAL_ONLY=0\n'
            f'{env_line}'
            'unset LOAD_MODEL_ARGS\n'
            'out=$(bash scripts/train/train_direct.bash)\n'
            'printf "%s\\n" "$out"\n'
        )
        res = runner.run(host, script, timeout=45)
        if res.returncode != 0:
            log_msg(f"[{host.name}] train submit failed for {job.id}: {(res.stderr or res.stdout).strip()}")
            return False
        m = re.search(r"Starting train script with PID (\d+)", res.stdout)
        if not m:
            log_msg(f"[{host.name}] could not parse train PID for {job.id}: {res.stdout.strip()}")
            return False
        pid = m.group(1)
        run_name = f"atom-{pid}"
        write_json_atomic(
            queue / f"{job.id}.run.json",
            {
                "id": job.id,
                "host": host.name,
                "scheduler": "direct",
                "run_name": run_name,
                "gpu": str(gpu),
                "rho": job.rho,
                "split": job.split,
                "seed": job.seed,
                "epoch": job.epoch,
                "model": job.model,
                "env": job.env_overrides,
                "test_modes": job.test_modes,
                "submitted_at": now_iso(),
            },
        )
        env_suffix = f" env={_format_env_overrides(job.env_overrides)}" if job.env_overrides else ""
        log_msg(
            f"{job.id} train={job.rho} split={job.split}{env_suffix} -> {host.name} {run_name} GPU={gpu}"
        )
        return True

    if host.scheduler == "slurm":
        wrap = (
            f"set -eo pipefail; {remote_cd(host.repo_dir)}; "
            f"export RHO_INPUT={shlex.quote(job.rho)} SPLIT_CONFIG={shlex.quote(job.split)} "
            f"SEED={job.seed} EPOCH={job.epoch} MODEL={shlex.quote(job.model)} "
            f"IF_ZMP_RESPONSE=0 IF_ZMP_OV=0 MOL0_NEUTRAL_ONLY=0 {env_inline}; unset LOAD_MODEL_ARGS; "
            'mkdir -p log; before=$(wc -l <log/save_pid.txt 2>/dev/null || echo 0); '
            'bash scripts/train/train_direct.bash --nolock; '
            'sleep 1; '
            'pid=$(tail -n +$((before + 1)) log/save_pid.txt | tail -n 1); '
            'while kill -0 "$pid" 2>/dev/null; do sleep 15; done'
        )
        sbatch_cmd = (
            "mkdir -p log && "
            f"sbatch --parsable -p {shlex.quote(host.partition)} --nodes=1 --ntasks-per-node=1 "
            f"--cpus-per-task={host.cpus_per_task} -J {shlex.quote('wl-' + job.id)} "
            f"-o {shlex.quote(f'log/slurm-wl-{job.id}-%j.out')} "
            f"-e {shlex.quote(f'log/slurm-wl-{job.id}-%j.err')} "
            f"--wrap {shlex.quote(wrap)}"
        )
        res = runner.run(host, sbatch_cmd, timeout=30)
        if res.returncode != 0:
            log_msg(f"[{host.name}] sbatch train failed for {job.id}: {(res.stderr or res.stdout).strip()}")
            return False
        slurm_id = res.stdout.strip().splitlines()[-1].split(";")[0]
        write_json_atomic(
            queue / f"{job.id}.run.json",
            {
                "id": job.id,
                "host": host.name,
                "scheduler": "slurm",
                "slurm_job_id": slurm_id,
                "run_name": "",
                "rho": job.rho,
                "split": job.split,
                "seed": job.seed,
                "epoch": job.epoch,
                "model": job.model,
                "env": job.env_overrides,
                "test_modes": job.test_modes,
                "submitted_at": now_iso(),
            },
        )
        log_msg(f"{job.id} train={job.rho} split={job.split} -> {host.name} slurm={slurm_id}")
        return True

    return False


def submit_test(
    runner: HostRunner,
    host: HostConfig,
    status: HostStatus,
    jid: str,
    run_name: str,
    epoch_spec: str,
    dataset: str,
    mode: str,
    queue: Path,
) -> bool:
    load_epoch = remote_checkpoint_exists(runner, host, run_name, epoch_spec)
    if not load_epoch:
        log_msg(f"[{host.name}] checkpoint not found for {jid} ({run_name}@{epoch_spec})")
        return False
    if not runner.git_pull_ff(host):
        return False

    diet_script, load_args, model_load, energy_col = test_load_spec(run_name, load_epoch, mode)
    test_script = diet_script if dataset == "gmtkn55-diet100" else "test/test.bash"
    collect_dataset = "gmtkn-diet100-def2" if dataset == "gmtkn55-diet100" else "gmtkn-def2"
    done_file = f"log/wishlist/test-{jid}-{mode}.done"
    log_file = f"log/wishlist/test-{jid}-{mode}.log"
    direct_log_dir = f"log/wishlist/direct-{jid}-{mode}"
    collect_log_dir = f"log/basis_{BASIS_ARGS}/{collect_dataset}"
    collect_log = f"{collect_log_dir}/collect_info_{model_load}_{load_epoch}_{energy_col}.log"

    if host.scheduler == "direct":
        gpu = status.available_gpus[0]
        worker = (
            "mkdir -p log/wishlist\n"
            f"cat <<'__WL_TEST_EOF__' > log/wishlist/.run-{jid}-{mode}.sh\n"
            "#!/usr/bin/env bash\n"
            "set -eo pipefail\n"
            "trap '' HUP\n"
            f"{remote_cd(host.repo_dir)}\n"
            "source scripts/__lib__/runtime.sh\n"
            f'exec 9>"log/gpu-{gpu}.lock"\n'
            'flock -n 9 || { echo "GPU lock held" >&2; exit 1; }\n'
            "test_rc=0; collect_rc=0\n"
            f'if LOAD_MODEL_ARGS_OVERRIDE={shlex.quote(load_args)} "$PYTHON_BIN" -u scripts/direct_run_per_gpu.py '
            f'--script {shlex.quote(test_script)} --model-indices 0 --gpus {gpu} --foreground '
            f'--log-dir {shlex.quote(direct_log_dir)} 9>&-; then test_rc=0; else test_rc=$?; fi\n'
            "exec 9>&-\n"
            f'src_dir={shlex.quote(f"validate/{BASIS_ARGS}_{model_load}/{load_epoch}")}\n'
            f'collect_log_dir={shlex.quote(collect_log_dir)}\n'
            f'collect_log={shlex.quote(collect_log)}\n'
            'exec 7>"log/wishlist/collect.lock"\n'
            "flock 7\n"
            'shopt -s nullglob; csvs=("$src_dir"/*.csv); shopt -u nullglob\n'
            "if ((${#csvs[@]})); then\n"
            '  mkdir -p "$collect_log_dir" validate\n'
            f'  rm -f validate/*{shlex.quote(f"{BASIS_ARGS}_{model_load}_gmtkn-def2_molecule_")}*.csv\n'
            '  cp -t validate -- "${csvs[@]}"\n'
            f'  if "$PYTHON_BIN" collect_info.py --model_load {shlex.quote(model_load)} '
            f'--epoch {shlex.quote(load_epoch)} --energy_column {shlex.quote(energy_col)} '
            f'--basis {shlex.quote(BASIS_ARGS)} --verbose 0 --frequency 30m --max_checks 0 '
            f'--data_set {shlex.quote(collect_dataset)} >"$collect_log" 2>&1; then collect_rc=0; else collect_rc=$?; fi\n'
            f'  rm -f validate/*{shlex.quote(f"{BASIS_ARGS}_{model_load}_gmtkn-def2_molecule_")}*.csv\n'
            '  printf "Collect log: %s (rc=%s)\\n" "$collect_log" "$collect_rc"\n'
            '  grep -E "summary|^Converged tests: " "$collect_log" || true\n'
            "else\n"
            '  printf "No CSVs found in %s\\n" "$src_dir"\n'
            "  collect_rc=1\n"
            "fi\n"
            "exec 7>&-\n"
            f'printf "test_rc=%s\\ncollect_rc=%s\\n" "$test_rc" "$collect_rc" > {shlex.quote(done_file)}\n'
            "__WL_TEST_EOF__\n"
            f"chmod +x log/wishlist/.run-{jid}-{mode}.sh\n"
            f"setsid -f bash log/wishlist/.run-{jid}-{mode}.sh >> {shlex.quote(log_file)} 2>&1 </dev/null\n"
        )
        res = runner.run(host, worker, timeout=30)
        if res.returncode != 0:
            log_msg(f"[{host.name}] test submit failed for {jid} ({mode}): {(res.stderr or res.stdout).strip()}")
            return False
        write_json_atomic(
            queue / f"{jid}.test.{mode}.json",
            {
                "id": jid,
                "host": host.name,
                "scheduler": "direct",
                "run_name": run_name,
                "epoch": load_epoch,
                "dataset": dataset,
                "mode": mode,
                "model_load": model_load,
                "energy_column": energy_col,
                "collect_dataset": collect_dataset,
                "collect_log": collect_log,
                "done_file": done_file,
                "gpu": str(gpu),
                "submitted_at": now_iso(),
            },
        )
        log_msg(f"{jid} test({dataset}/{mode}) -> {host.name} {run_name}@{load_epoch} GPU={gpu}")
        return True

    if host.scheduler == "slurm":
        sbatch_cmd = (
            f'LOAD_MODEL_ARGS_OVERRIDE={shlex.quote(load_args)} '
            f'sbatch --parsable --export=ALL {shlex.quote("scripts/" + test_script)}'
        )
        res = runner.run(host, sbatch_cmd, timeout=30)
        if res.returncode != 0:
            log_msg(f"[{host.name}] sbatch test failed for {jid} ({mode}): {(res.stderr or res.stdout).strip()}")
            return False
        slurm_id = res.stdout.strip().splitlines()[-1].split(";")[0]
        write_json_atomic(
            queue / f"{jid}.test.{mode}.json",
            {
                "id": jid,
                "host": host.name,
                "scheduler": "slurm",
                "slurm_job_id": slurm_id,
                "run_name": run_name,
                "epoch": load_epoch,
                "dataset": dataset,
                "mode": mode,
                "model_load": model_load,
                "energy_column": energy_col,
                "collect_dataset": collect_dataset,
                "collect_log": collect_log,
                "done_file": done_file,
                "submitted_at": now_iso(),
            },
        )
        log_msg(f"{jid} test({dataset}/{mode}) -> {host.name} {run_name}@{load_epoch} slurm={slurm_id}")
        return True

    return False


def submit_gen(
    runner: HostRunner,
    host: HostConfig,
    job: GenJob,
    queue: Path,
) -> bool:
    if not runner.git_pull_ff(host):
        return False
    check = runner.run(host, f"[[ -f {shlex.quote(f'configs/{job.config}')} ]]", timeout=15)
    if check.returncode != 0:
        log_msg(f"[{host.name}] Missing configs/{job.config} for {job.id}; skipping")
        return False
    log_dir = f"log/wishlist/direct-gen-{job.id}"
    device_flag = "--cpu" if job.mode == "cpu" else "--gpus 0"
    script = (
        "source scripts/__lib__/runtime.sh 2>/dev/null || true\n"
        'py="${PYTHON_BIN:-python3}"\n'
        f"mkdir -p {shlex.quote(log_dir)}\n"
        f"GEN_CONFIG={shlex.quote(job.config)} setsid -f \"$py\" -u scripts/direct_run_per_gpu.py "
        f"--script scripts/gen_data/gen_data_direct.bash {device_flag} "
        f"--array {shlex.quote(f'0-{job.mp_total - 1}%{job.mp_total}')} "
        f"--foreground --log-dir {shlex.quote(log_dir)} "
        f"> {shlex.quote(log_dir + '/launcher.out')} 2>&1 </dev/null\n"
    )
    res = runner.run(host, script, timeout=30)
    if res.returncode != 0:
        log_msg(f"[{host.name}] gen submit failed for {job.id}: {(res.stderr or res.stdout).strip()}")
        return False
    write_json_atomic(
        queue / f"{job.id}.gen.json",
        {
            "id": job.id,
            "host": host.name,
            "config": job.config,
            "mp_total": job.mp_total,
            "mode": job.mode,
            "sync_to": job.sync_to,
            "log_dir": log_dir,
            "submitted_at": now_iso(),
        },
    )
    log_msg(f"{job.id} gen({job.config}, mp={job.mp_total}, {job.mode}) -> {host.name}")
    return True


def _run_rsync_pair(
    runner: HostRunner,
    cfg: Config,
    src_host: HostConfig,
    dst_host: HostConfig,
    rel_paths: Sequence[str],
) -> bool:
    if src_host.name == dst_host.name:
        return True
    central = cfg.hosts[cfg.central_host]
    if dst_host.name == central.name:
        initiator = central
        cmds = [
            f"mkdir -p {shlex.quote(rel)} && rsync -az --exclude 'trash' --exclude 'backup' --exclude 'saved' "
            f"{shlex.quote(rsync_endpoint(src_host, rel) + '/')} {shlex.quote(rel + '/')}"
            if rel.endswith("/")
            else f"mkdir -p $(dirname {shlex.quote(rel)}) && rsync -az "
            f"{shlex.quote(rsync_endpoint(src_host, rel))} {shlex.quote(rel)}"
            for rel in rel_paths
        ]
    else:
        initiator = src_host
        cmds = [
            f"rsync -az --exclude 'trash' --exclude 'backup' --exclude 'saved' "
            f"{shlex.quote(rel)} {shlex.quote(rsync_endpoint(dst_host, rel))}"
            for rel in rel_paths
        ]
    script = "\n".join(cmds)
    res = runner.run(initiator, script, timeout=600)
    if res.returncode != 0:
        log_msg(f"[sync] {src_host.name}->{dst_host.name} failed: {(res.stderr or res.stdout).strip()}")
        return False
    return True


def submit_sync(runner: HostRunner, cfg: Config, job: SyncJob, queue: Path) -> bool:
    src_host = cfg.hosts[job.src]
    log_file = f"log/wishlist/sync-{job.id}.log"
    done_file = f"log/wishlist/sync-{job.id}.done"
    if job.kind == "full":
        omit_arg = f" --omit {shlex.quote(job.target)}" if job.target else ""
        body = f"bash scripts/work/sync.sh{omit_arg}"
        initiator = src_host
    else:
        lines: List[str] = []
        rel = ""
        if job.kind == "checkpoint":
            rel = f"checkpoints/checkpoint_{job.target}/" if job.target and job.target != "all" else "checkpoints/"
        elif job.kind == "validate":
            rel = f"validate/{job.target}/" if job.target and job.target != "all" else "validate/"
        elif job.kind == "data":
            rel = "data/grids_dft/"
        initiator = src_host
        for dst_name in job.dst:
            dst_host = cfg.hosts[dst_name]
            lines.append(
                f"rsync -Pauv --exclude 'trash' --exclude 'backup' --exclude 'saved' "
                f"{shlex.quote(rel)} {shlex.quote(rsync_endpoint(dst_host, rel))}"
            )
        body = "\n".join(lines)
    script = (
        "mkdir -p log/wishlist\n"
        f"cat <<'__WL_SYNC_EOF__' > log/wishlist/.sync-{job.id}.sh\n"
        "#!/usr/bin/env bash\n"
        "set -eo pipefail\n"
        f"{remote_cd(initiator.repo_dir)}\n"
        f"{body}\n"
        f'echo 0 > {shlex.quote(done_file)}\n'
        "__WL_SYNC_EOF__\n"
        f"chmod +x log/wishlist/.sync-{job.id}.sh\n"
        f"setsid -f bash log/wishlist/.sync-{job.id}.sh >> {shlex.quote(log_file)} 2>&1 </dev/null\n"
    )
    res = runner.run(initiator, script, timeout=30)
    if res.returncode != 0:
        log_msg(f"[{initiator.name}] sync submit failed for {job.id}: {(res.stderr or res.stdout).strip()}")
        return False
    write_json_atomic(
        queue / f"{job.id}.sync.json",
        {
            "id": job.id,
            "kind": job.kind,
            "src": job.src,
            "dst": job.dst,
            "target": job.target,
            "done_file": done_file,
            "submitted_at": now_iso(),
        },
    )
    log_msg(f"{job.id} sync({job.kind}) {job.src}->{','.join(job.dst) or 'all'}")
    return True


def register_calculator_on_central(
    runner: HostRunner,
    central: HostConfig,
    calc_script: str,
    model_load: str,
    epoch: str,
    energy_col: str,
    note: str,
) -> bool:
    prefix = f"{model_load}:{epoch}:{energy_col}:"
    entry = f"{prefix}{note}"
    py_code = (
        "import os, sys, tempfile\n"
        f"path = {calc_script!r}\n"
        f"prefix = {prefix!r}\n"
        f"entry = {entry!r}\n"
        "lines = open(path, encoding='utf-8').read().splitlines(True)\n"
        "in_arr = False\n"
        "for ln in lines:\n"
        "    s = ln.strip()\n"
        "    if s.startswith('export model_load_epoch_pairs=('): in_arr = True; continue\n"
        "    if in_arr and s == ')': in_arr = False; continue\n"
        "    if in_arr and not s.startswith('#') and s.lstrip('\"').startswith(prefix):\n"
        "        sys.exit(0)\n"
        "out = []; in_arr = False; inserted = False\n"
        "for ln in lines:\n"
        "    s = ln.strip()\n"
        "    if s.startswith('export model_load_epoch_pairs=('): in_arr = True\n"
        "    elif in_arr and s == ')':\n"
        "        out.append(f'    \"{entry}\"\\n'); in_arr = False; inserted = True\n"
        "    out.append(ln)\n"
        "if not inserted: sys.exit(1)\n"
        "st = os.stat(path)\n"
        "fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or '.')\n"
        "try:\n"
        "    with os.fdopen(fd, 'w', encoding='utf-8') as f: f.writelines(out)\n"
        "    os.chmod(tmp, st.st_mode)\n"
        "    os.replace(tmp, path)\n"
        "except Exception:\n"
        "    if os.path.exists(tmp): os.unlink(tmp)\n"
        "    raise\n"
        "print('REGISTERED', path, entry)\n"
    )
    script = (
        "mkdir -p log/wishlist\n"
        'exec 7>"log/wishlist/collect.lock"\n'
        "flock 7\n"
        f"python3 -c {shlex.quote(py_code)}\n"
        "exec 7>&-\n"
    )
    res = runner.run(central, script, timeout=20)
    if res.returncode != 0:
        log_msg(f"[{central.name}] calculator register failed for {entry}: {(res.stderr or res.stdout).strip()}")
        return False
    if "REGISTERED" in res.stdout:
        log_msg(f"[{central.name}] Registered in {calc_script}: {entry}")
    return True


def finalize_completed_jobs(runner: HostRunner, cfg: Config, queue: Path) -> None:
    central = cfg.hosts[cfg.central_host]

    for rec_path in sorted(queue.glob("*.run.json")):
        rec = read_json(rec_path)
        if not rec or rec.get("scheduler") != "slurm" or rec.get("run_name"):
            continue
        host = cfg.hosts.get(rec["host"])
        if not host:
            continue
        run_name = remote_resolve_slurm_run(runner, host, rec["id"], str(rec["slurm_job_id"]))
        if run_name:
            rec["run_name"] = run_name
            write_json_atomic(rec_path, rec)
            log_msg(f"{rec['id']} resolved slurm={rec['slurm_job_id']} -> {run_name}")

    for rec_path in sorted(queue.glob("*.test.*.json")):
        if rec_path.name.endswith(".done.json"):
            continue
        rec = read_json(rec_path)
        if not rec:
            continue
        done_marker = queue / f"{rec['id']}.test.{rec['mode']}.done.json"
        if done_marker.is_file():
            continue
        host = cfg.hosts.get(rec["host"])
        if not host:
            continue
        if rec.get("scheduler") == "slurm":
            sq = runner.run(host, f"squeue -j {shlex.quote(str(rec['slurm_job_id']))} -h", timeout=15)
            if sq.returncode != 0 or sq.stdout.strip():
                continue
            # Run collect_info on the Slurm host once the array completes.
            collect_cmd = (
                "source scripts/__lib__/runtime.sh\n"
                "mkdir -p log/wishlist\n"
                'exec 7>"log/wishlist/collect.lock"\n'
                "flock 7\n"
                f'src_dir={shlex.quote("validate/" + BASIS_ARGS + "_" + rec["model_load"] + "/" + rec["epoch"])}\n'
                f'collect_log={shlex.quote(rec["collect_log"])}\n'
                'mkdir -p "$(dirname "$collect_log")" validate\n'
                'shopt -s nullglob; csvs=("$src_dir"/*.csv); shopt -u nullglob\n'
                "if ((${#csvs[@]})); then\n"
                '  cp -t validate -- "${csvs[@]}"\n'
                f'  "$PYTHON_BIN" collect_info.py --model_load {shlex.quote(rec["model_load"])} '
                f'--epoch {shlex.quote(rec["epoch"])} --energy_column {shlex.quote(rec["energy_column"])} '
                f'--basis {shlex.quote(BASIS_ARGS)} --verbose 0 --frequency 30m --max_checks 0 '
                f'--data_set {shlex.quote(rec["collect_dataset"])} >"$collect_log" 2>&1\n'
                f'  rm -f validate/*{shlex.quote(BASIS_ARGS + "_" + rec["model_load"] + "_gmtkn-def2_molecule_")}*.csv\n'
                f'  printf "test_rc=0\\ncollect_rc=0\\n" > {shlex.quote(rec["done_file"])}\n'
                "else\n"
                f'  printf "test_rc=1\\ncollect_rc=1\\n" > {shlex.quote(rec["done_file"])}\n'
                "fi\n"
                "exec 7>&-\n"
            )
            runner.run(host, collect_cmd, timeout=180)

        chk = runner.run(host, f"cat {shlex.quote(rec['done_file'])} 2>/dev/null || true", timeout=15)
        if chk.returncode != 0 or not chk.stdout.strip():
            continue
        kv = {}
        for ln in chk.stdout.splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                kv[k.strip()] = v.strip()
        test_rc = kv.get("test_rc", "1")
        collect_rc = kv.get("collect_rc", "1")
        if test_rc == "0" and collect_rc == "0":
            synced = True
            if host.name != central.name:
                pid = rec["run_name"][5:] if rec["run_name"].startswith("atom-") else rec["run_name"]
                synced = _run_rsync_pair(
                    runner,
                    cfg,
                    host,
                    central,
                    [
                        f"checkpoints/checkpoint_{rec['run_name']}/",
                        f"validate/{BASIS_ARGS}_{rec['model_load']}/{rec['epoch']}/",
                        f"log/train-{pid}.log",
                        rec["collect_log"],
                    ],
                )
            if not synced:
                continue
            note = calculator_note(queue, rec["id"], rec["run_name"])
            calc_script = calculator_script_for(rec["dataset"], rec["mode"])
            register_calculator_on_central(
                runner,
                central,
                calc_script,
                rec["model_load"],
                rec["epoch"],
                rec["energy_column"],
                note,
            )
        write_json_atomic(
            done_marker,
            {
                "id": rec["id"],
                "host": host.name,
                "test_rc": test_rc,
                "collect_rc": collect_rc,
                "finalized_at": now_iso(),
            },
        )
        log_msg(f"{rec['id']} test({rec['mode']}) finalized (test_rc={test_rc}, collect_rc={collect_rc})")

    for rec_path in sorted(queue.glob("*.gen.json")):
        rec = read_json(rec_path)
        if not rec or not rec.get("sync_to"):
            continue
        marker = queue / f"{rec['id']}.gen.synced.json"
        if marker.is_file():
            continue
        host = cfg.hosts.get(rec["host"])
        if not host:
            continue
        ec = runner.run(host, f"cat {shlex.quote(rec['log_dir'] + '/exit-code')} 2>/dev/null || true", timeout=15)
        if ec.returncode != 0 or ec.stdout.strip() != "0":
            continue
        ok = True
        for dst_name in rec["sync_to"]:
            if not _run_rsync_pair(runner, cfg, host, cfg.hosts[dst_name], ["data/grids_dft/"]):
                ok = False
        if ok:
            write_json_atomic(marker, {"id": rec["id"], "synced_to": rec["sync_to"], "synced_at": now_iso()})
            log_msg(f"{rec['id']} gen grids synced to {','.join(rec['sync_to'])}")


def migrate_from_host(cfg: Config, runner: HostRunner, host_name: str, queue: Path, wishlist_path: Path) -> None:
    if host_name not in cfg.hosts:
        raise ValueError(f"Unknown host '{host_name}'")
    host = cfg.hosts[host_name]
    queue.mkdir(parents=True, exist_ok=True)
    res = runner.run(
        host,
        'echo __RUN__\n'
        'for f in log/wishlist/*.run; do [ -f "$f" ] && printf "FILE:%s\\n" "${f##*/}" && cat "$f"; done\n'
        'echo __TEST__\n'
        'for f in log/wishlist/*.test.*; do [ -f "$f" ] && printf "FILE:%s\\n" "${f##*/}" && cat "$f"; done\n'
        'echo __MD__\n'
        'cat scripts/wishlist/wishlist.md 2>/dev/null || true\n',
        timeout=30,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to read state from {host_name}: {res.stderr.strip()}")

    section = ""
    cur_file = ""
    runs: Dict[str, str] = {}
    tests: Dict[str, str] = {}
    md_lines: List[str] = []
    for ln in res.stdout.splitlines():
        if ln in {"__RUN__", "__TEST__", "__MD__"}:
            section = ln
            cur_file = ""
        elif section == "__RUN__":
            if ln.startswith("FILE:"):
                cur_file = ln[5:]
            elif cur_file and ln.strip():
                runs[cur_file] = ln.strip()
        elif section == "__TEST__":
            if ln.startswith("FILE:"):
                cur_file = ln[5:]
            elif cur_file and ln.strip():
                tests[cur_file] = ln.strip()
        elif section == "__MD__":
            md_lines.append(ln)

    imported = 0
    for fname, line in runs.items():
        jid = fname[:-4]
        out_path = queue / f"{jid}.run.json"
        if out_path.is_file():
            continue
        parts = line.split()
        gpu = parts[1].split("=", 1)[1] if len(parts) > 1 and parts[1].startswith("GPU=") else ""
        write_json_atomic(
            out_path,
            {
                "id": jid,
                "host": host_name,
                "scheduler": host.scheduler,
                "run_name": parts[0],
                "gpu": gpu,
                "rho": parts[3] if len(parts) > 3 else "",
                "split": parts[4] if len(parts) > 4 else "",
                "seed": int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else "",
                "epoch": int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else "",
                "migrated_from": host_name,
            },
        )
        imported += 1

    for fname, line in tests.items():
        jid, mode = fname.split(".test.", 1)
        out_path = queue / f"{jid}.test.{mode}.json"
        if out_path.is_file():
            continue
        parts = line.split()
        kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
        run_name = parts[1] if len(parts) > 1 else ""
        epoch = kv.get("epoch", "")
        dataset = kv.get("dataset", "gmtkn55-diet100")
        _, _, model_load, energy_col = test_load_spec(run_name, epoch, mode)
        collect_dataset = "gmtkn-diet100-def2" if dataset == "gmtkn55-diet100" else "gmtkn-def2"
        write_json_atomic(
            out_path,
            {
                "id": jid,
                "host": host_name,
                "scheduler": host.scheduler,
                "run_name": run_name,
                "epoch": epoch,
                "dataset": dataset,
                "mode": mode,
                "model_load": model_load,
                "energy_column": energy_col,
                "collect_dataset": collect_dataset,
                "collect_log": f"log/basis_{BASIS_ARGS}/{collect_dataset}/collect_info_{model_load}_{epoch}_{energy_col}.log",
                "done_file": f"log/wishlist/test-{jid}-{mode}.done",
                "gpu": kv.get("GPU", ""),
                "migrated_from": host_name,
            },
        )
        imported += 1

    migrated_md: List[str] = []
    kind = ""
    for ln in md_lines:
        s = ln.strip()
        if s.startswith("|") and not re.match(r"^\s*\|[\s:|-]+\|?\s*$", s):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cells[0] == "id":
                if len(cells) > 1 and cells[1] == "rho":
                    kind = "train"
                    migrated_md.append("| id | hosts | rho | split | seed | epoch | test | model | env |")
                    continue
                if len(cells) > 1 and cells[1] == "run":
                    kind = "test"
                    migrated_md.append("| id | hosts | run | epoch | dataset | mode |")
                    continue
            elif kind == "train" and len(cells) >= 5:
                test_col = cells[5] if len(cells) >= 6 else "scf-vv10"
                env_col = cells[6] if len(cells) >= 7 and cells[6] else "-"
                migrated_md.append(
                    f"| {cells[0]} | {host_name} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {test_col} | {DEFAULT_MODEL} | {env_col} |"
                )
                continue
            elif kind == "test" and len(cells) >= 4:
                mode_col = cells[4] if len(cells) >= 5 else "scf-vv10"
                migrated_md.append(
                    f"| {cells[0]} | {host_name} | {cells[1]} | {cells[2]} | {cells[3]} | {mode_col} |"
                )
                continue
        elif s.startswith("|") and kind in {"train", "test"}:
            migrated_md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |" if kind == "train" else "| --- | --- | --- | --- | --- | --- |")
            continue
        migrated_md.append(ln)

    target_md = wishlist_path if not wishlist_path.exists() else wishlist_path.with_name("wishlist.migrated.md")
    target_md.write_text("\n".join(migrated_md) + "\n", encoding="utf-8")
    print(f"Imported {imported} receipt(s) from {host_name} into {queue}")
    print(f"Wrote migrated wishlist to {target_md}")
    print(f"Next: python3 scripts/wishlist/wishlist.py")
    print(f"Then stop remote daemon: ssh {host.ssh_target} 'kill -TERM $(cat {host.repo_dir}/log/wishlist/dispatcher.pid)'")


def run_cycle(cfg: Config, runner: HostRunner, wishlist_path: Path, queue: Path, preview: bool) -> int:
    runner.begin_poll()
    wl = parse_wishlist(wishlist_path, set(cfg.hosts))
    statuses = {name: probe_host(runner, h) for name, h in cfg.hosts.items()}

    if not preview:
        finalize_completed_jobs(runner, cfg, queue)

    pending_train: List[TrainJob] = []
    pending_test: List[Tuple[str, List[str], str, str, str, str]] = []
    waiting_test: List[Tuple[str, str, str, str, str, str]] = []
    pending_gen: List[GenJob] = []
    pending_sync: List[SyncJob] = []

    for job in wl.train_jobs:
        rec = read_run_receipt(queue, job.id)
        if not rec:
            pending_train.append(job)
            continue
        if not job.test_modes:
            continue
        remaining = [m for m in job.test_modes if not has_test_receipt(queue, job.id, m)]
        if not remaining:
            continue
        run_name = rec.get("run_name", "")
        train_host_name = rec.get("host", "")
        train_host = cfg.hosts.get(train_host_name)
        load_epoch = None
        if run_name and train_host and statuses.get(train_host_name, HostStatus("", "", False)).reachable:
            load_epoch = remote_check_train_done(runner, train_host, run_name, cfg.post_train_preferred_epoch)
        if load_epoch:
            for m in remaining:
                pending_test.append((job.id, [train_host_name], run_name, load_epoch, "gmtkn55-diet100", m))
        else:
            waiting_test.append((job.id, train_host_name, run_name or f"slurm:{rec.get('slurm_job_id', '?')}", job.rho, "gmtkn55-diet100", ",".join(remaining)))

    for job in wl.test_jobs:
        for m in job.modes:
            if not has_test_receipt(queue, job.id, m):
                pending_test.append((job.id, job.hosts, job.run, job.epoch, job.dataset, m))

    for job in wl.gen_jobs:
        if not (queue / f"{job.id}.gen.json").is_file():
            pending_gen.append(job)

    for job in wl.sync_jobs:
        if not (queue / f"{job.id}.sync.json").is_file():
            pending_sync.append(job)

    if preview:
        for name in cfg.hosts:
            st = statuses[name]
            if not st.reachable:
                print(f"Host {name} ({st.scheduler}): UNREACHABLE ({st.error})")
            elif st.scheduler == "direct":
                hc = cfg.hosts[name]
                mi = "cap" if st.min_idle is None else str(st.min_idle)
                print(
                    f"Host {name} (direct): my_gpus={st.my_gpu_count}/{hc.max_gpus} "
                    f"fair_share={hc.fair_share_gpus} min_idle={mi} "
                    f"eligible={st.eligible} idle={st.available_gpus}"
                )
            else:
                print(
                    f"Host {name} ({st.scheduler}): active={st.active_jobs}/{st.max_jobs} "
                    f"eligible={st.eligible}"
                )
        for job in pending_train:
            env_suffix = f" env={_format_env_overrides(job.env_overrides)}" if job.env_overrides else ""
            print(
                f"Pending train: {job.id} hosts={','.join(job.hosts)} "
                f"train={job.rho} split={job.split} seed={job.seed} epoch={job.epoch} "
                f"model={job.model}{env_suffix}"
            )
        for jid, hosts, run_name, epoch, dataset, mode in pending_test:
            rec = read_run_receipt(queue, jid) or find_run_receipt_by_name(queue, run_name)
            rho = rec.get("rho", "unknown") if rec else "unknown"
            print(f"Pending test: {jid} hosts={','.join(hosts)} {run_name}@{epoch} train={rho} test={dataset}/{mode}")
        for jid, thost, run_name, rho, dataset, modes in waiting_test:
            print(f"Waiting for train completion: {jid} host={thost} {run_name} train={rho} test={dataset}/{modes}")
        for job in pending_gen:
            print(f"Pending gen: {job.id} hosts={','.join(job.hosts)} config={job.config} mp={job.mp_total} mode={job.mode}")
        for job in pending_sync:
            print(f"Pending sync: {job.id} kind={job.kind} src={job.src} dst={','.join(job.dst) or 'all'} target={job.target or '-'}")
        return 0

    dispatched_hosts: Set[str] = set()

    for jid, hosts, run_name, epoch, dataset, mode in pending_test:
        for hname in hosts:
            if hname in dispatched_hosts:
                continue
            st = statuses[hname]
            if st.eligible and submit_test(runner, cfg.hosts[hname], st, jid, run_name, epoch, dataset, mode, queue):
                dispatched_hosts.add(hname)
                break

    for job in pending_train:
        for hname in job.hosts:
            if hname in dispatched_hosts:
                continue
            st = statuses[hname]
            if st.eligible and submit_train(runner, cfg.hosts[hname], st, job, queue):
                dispatched_hosts.add(hname)
                break

    for job in pending_gen:
        for hname in job.hosts:
            if hname in dispatched_hosts:
                continue
            st = statuses[hname]
            if st.eligible and submit_gen(runner, cfg.hosts[hname], job, queue):
                dispatched_hosts.add(hname)
                break

    for job in pending_sync:
        if job.src in dispatched_hosts:
            continue
        if statuses[job.src].reachable and submit_sync(runner, cfg, job, queue):
            dispatched_hosts.add(job.src)

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-host wish list dispatcher.")
    parser.add_argument("--hosts", default="scripts/wishlist/wishlist.hosts.json")
    parser.add_argument("--wishlist", default="scripts/wishlist/wishlist.md")
    parser.add_argument("--queue", default="log/wishlist")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--migrate-from", metavar="HOST")
    args = parser.parse_args(argv)

    cfg = load_hosts_config(Path(args.hosts))
    runner = HostRunner(cfg)
    queue = Path(args.queue)
    wishlist_path = Path(args.wishlist)

    if args.migrate_from:
        migrate_from_host(cfg, runner, args.migrate_from, queue, wishlist_path)
        return 0

    if not args.run:
        return run_cycle(cfg, runner, wishlist_path, queue, preview=True)

    queue.mkdir(parents=True, exist_ok=True)
    lock_path = queue / "dispatcher.pid"
    lock_fp = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("A multi-host wish list dispatcher is already running.", file=sys.stderr)
        return 1
    lock_fp.seek(0)
    lock_fp.truncate()
    lock_fp.write(f"{os.getpid()}\n")
    lock_fp.flush()

    while True:
        try:
            run_cycle(cfg, runner, wishlist_path, queue, preview=False)
        except Exception as exc:
            log_msg(f"Poll error: {exc}")
        time.sleep(cfg.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
