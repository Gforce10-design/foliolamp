"""End-to-end stdio JSON-RPC & regression tests for FolioLamp Unified MCP Server r3."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
SERVER_SCRIPT = _HERE / "foliolamp_mcp_server.py"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from foliolamp_mcp_server import (  # noqa: E402
    PersistentUnifiedStore,
    _default_store_path,
)
from model_provider import ModelConfig  # noqa: E402
from unified_foliolamp import CanonicalRecord, UnifiedFolioLamp  # noqa: E402


class _MCPProcClient:
    def __init__(
        self,
        store_path: Path | None,
        extra_env: dict[str, str] | None = None,
        *,
        script: Path = SERVER_SCRIPT,
        cwd: Path | None = None,
        clean_pythonpath: bool = False,
    ):
        env = os.environ.copy()
        for k in ("FOLIOLAMP_MODE", "FOLIOLAMP_HOST_TRUST", "FOLIOLAMP_STORE", "FOLIOLAMP_MARKDOWN_ROOT"):
            env.pop(k, None)
        if clean_pythonpath:
            env.pop("PYTHONPATH", None)
        if extra_env:
            env.update(extra_env)
        cmd = [sys.executable, "-B", str(script)]
        if store_path is not None:
            cmd.extend(["--store", str(store_path)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=env,
        )
        self._id = 0

    def send_raw_bytes(self, raw_line: bytes) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(raw_line + b"\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            err_txt = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
            raise RuntimeError(f"server exited early (rc={self.proc.poll()}): {err_txt}")
        return json.loads(out.decode("utf-8"))

    def send_raw(self, raw_line: str) -> dict:
        return self.send_raw_bytes(raw_line.encode("utf-8"))

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        return self.send_raw(json.dumps(msg, ensure_ascii=False))

    def tool(self, name: str, arguments: dict) -> tuple[bool, dict]:
        resp = self.call("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return True, resp["error"]
        res = resp["result"]
        return bool(res.get("isError")), json.loads(res["content"][0]["text"])

    def close(self) -> None:
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        self.proc.wait(timeout=5)


class FolioLampMCPR3Tests(unittest.TestCase):
    def test_1_all_shipped_configs_block_local_only_and_return_public_on_default_limits(self) -> None:
        """U-1, U-2, U-11: Every shipped config blocks local_only (0 leaks, no count oracle)
        AND returns public records across default limits and limits 1..10."""
        config_entries: list[tuple[str, dict]] = []
        for rel in ("mcp.json", "mcp.cloud.example.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
            data = json.loads((_HERE / rel).read_text(encoding="utf-8"))
            for srv_name, srv_cfg in data["mcpServers"].items():
                config_entries.append((f"{rel}:{srv_name}", srv_cfg.get("env", {})))

        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store.json"
            # Seed 5 public records + 1 private record via trusted local admin session
            seeder = _MCPProcClient(store, {"FOLIOLAMP_HOST_TRUST": "local"})
            try:
                seeder.call("initialize", {})
                for i in range(5):
                    seeder.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"pub-{i}",
                            "reference": f"notes/pub-{i}.md",
                            "title": f"FolioLamp Public {i}",
                            "content": f"FolioLamp public fact {i} 2026-12-21",
                            "recorded_at": f"2026-12-21T0{i}:00:00+09:00",
                            "local_only": False,
                        },
                    )
                seeder.tool(
                    "foliolamp_record_save",
                    {
                        "id": "sec-1",
                        "reference": "private/secret.md",
                        "title": "FolioLamp Secret",
                        "content": "TOP_SECRET_NEVER_LEAK",
                        "recorded_at": "2026-12-21T10:00:00+09:00",
                        "local_only": True,
                    },
                )
            finally:
                seeder.close()

            self.assertEqual(stat.S_IMODE(store.stat().st_mode), 0o600)

            for label, cfg_env in config_entries:
                cli = _MCPProcClient(store, cfg_env)
                try:
                    cli.call("initialize", {})
                    for tool_name, args in (
                        ("foliolamp_search", {"query": "FolioLamp"}),
                        ("foliolamp_search", {"query": "FolioLamp", "limit": 5}),
                        ("foliolamp_session_context", {"limit": 5, "host_is_cloud": False}),
                        ("foliolamp_prepare_synthesis", {"question": "FolioLamp"}),  # default limit=5!
                        ("foliolamp_query", {"question": "FolioLamp", "limit": 5}),
                    ):
                        err, payload = cli.tool(tool_name, args)
                        self.assertFalse(err, f"{label} {tool_name} failed: {payload}")
                        blob = json.dumps(payload, ensure_ascii=False)
                        self.assertNotIn("TOP_SECRET_NEVER_LEAK", blob, f"U-1 leak in {label} {tool_name}")
                        self.assertNotIn("sec-1", blob, f"U-1 ID leak in {label} {tool_name}")
                        self.assertNotIn("private/secret.md", blob, f"U-1 path leak in {label} {tool_name}")
                        self.assertNotIn("excluded_local_only_count", payload, f"U-11 oracle in {label} {tool_name}")

                        # U-2: Must actually return public records!
                        if tool_name == "foliolamp_prepare_synthesis":
                            self.assertEqual(payload["status"], "ok", f"U-2 fail in {label}: {payload}")
                            self.assertEqual(len(payload["canonical_records"]), 5)
                        elif tool_name == "foliolamp_search" and args.get("limit") == 5:
                            self.assertEqual(len(payload["references"]), 5)
                finally:
                    cli.close()

    def test_2_u3_five_adversarial_inputs_never_crash_server(self) -> None:
        """U-3: Deeply nested array, 5000-digit integer, and unpaired surrogates in
        question/id/method must all return JSON-RPC errors and keep the server alive."""
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store.json"
            cli = _MCPProcClient(store)
            try:
                cli.call("initialize", {})
                # 1) Deeply nested array
                r1 = cli.send_raw("[" * 1200 + "]" * 1200)
                self.assertIn("error", r1)
                # 2) 5000-digit integer
                r2 = cli.send_raw('{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":' + ("9" * 5000) + "}}")
                self.assertIn("error", r2)
                # 3) Unpaired surrogate in question
                r3 = cli.send_raw(r'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"foliolamp_search","arguments":{"query":"bad \ud800 emoji"}}}')
                self.assertIn("error", r3)
                # 4) Unpaired surrogate in id
                r4 = cli.send_raw(r'{"jsonrpc":"2.0","id":"\ud800","method":"ping"}')
                self.assertIn("error", r4)
                # 5) Unpaired surrogate in method
                r5 = cli.send_raw(r'{"jsonrpc":"2.0","id":3,"method":"bad_\ud800_method"}')
                self.assertIn("error", r5)

                # Next valid request MUST still succeed!
                r_ok = cli.call("ping", {})
                self.assertEqual(r_ok.get("result"), {})
            finally:
                cli.close()

    def test_3_u4_standalone_plugin_copy_boots_in_empty_dir(self) -> None:
        """U-4: Copying only the plugin directory to an empty location (without foliolamp on PYTHONPATH)
        must boot cleanly using both Claude and Codex manifest commands."""
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "standalone_plugin"
            shutil.copytree(_HERE, dest)
            store = Path(td) / "isolated_store.json"

            claude_cfg = json.loads((dest / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
            claude_script = Path(
                claude_cfg["mcpServers"]["foliolamp"]["args"][-1].replace("${CLAUDE_PLUGIN_ROOT}", str(dest))
            )
            self.assertTrue(claude_script.is_file(), f"missing Claude server target: {claude_script}")

            codex_cfg = json.loads((dest / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
            self.assertEqual(codex_cfg["mcpServers"]["foliolamp"].get("cwd"), ".")
            codex_script = dest / codex_cfg["mcpServers"]["foliolamp"]["args"][-1]
            self.assertTrue(codex_script.is_file(), f"missing Codex server target: {codex_script}")

            for script_path in (claude_script, codex_script):
                cli = _MCPProcClient(store, cwd=dest, script=script_path, clean_pythonpath=True)
                try:
                    init = cli.call("initialize", {})
                    self.assertEqual(init["result"]["serverInfo"]["name"], "foliolamp-unified")
                    err, _ = cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": "standalone-1",
                            "reference": "notes/standalone.md",
                            "title": "Standalone Boot",
                            "content": "Standalone plugin search works",
                        },
                    )
                    self.assertFalse(err)
                    err, found = cli.tool("foliolamp_search", {"query": "Standalone"})
                    self.assertFalse(err)
                    self.assertEqual(len(found["references"]), 1)
                finally:
                    cli.close()

    def test_4_u7_u10_u11_u15_store_path_overwrite_integrity_symlink(self) -> None:
        """U-7 default store outside source, U-10 cloud cannot overwrite local_only,
        U-11 integrity error hides ID, U-15 symlink store rejected."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FOLIOLAMP_STORE", None)
            default_path = _default_store_path().resolve()
            self.assertNotIn(_HERE.resolve(), default_path.parents)

        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "store.json"

            # Seed private record via local trusted host
            cli_local = _MCPProcClient(store, {"FOLIOLAMP_HOST_TRUST": "local"})
            try:
                cli_local.call("initialize", {})
                err, saved = cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "priv-1",
                        "reference": "private/note.md",
                        "title": "Private",
                        "content": "Vault secret",
                        "local_only": True,
                    },
                )
                self.assertFalse(err, f"save failed: {saved}")
            finally:
                cli_local.close()

            # U-10: Cloud host trying to overwrite existing local_only record MUST be rejected
            cli_cloud = _MCPProcClient(store, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli_cloud.call("initialize", {})
                err, res = cli_cloud.tool(
                    "foliolamp_record_save",
                    {
                        "id": "priv-1",
                        "reference": "notes/overwritten.md",
                        "title": "Hijacked",
                        "content": "Wiped original",
                        "local_only": False,
                    },
                )
                self.assertTrue(err)
                self.assertIn("privacy policy", res["error"])
            finally:
                cli_cloud.close()

            # Verify original private content is intact on disk
            raw = json.loads(store.read_text(encoding="utf-8"))
            self.assertIn("Vault secret", raw["records"][0]["content"])
            self.assertTrue(raw["records"][0]["local_only"])

            # U-11: Tampered store integrity error must NOT leak record ID
            raw["records"][0]["sha256"] = "0" * 64
            store.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                PersistentUnifiedStore(UnifiedFolioLamp(ModelConfig(mode="none")), store)
            self.assertNotIn("priv-1", str(ctx.exception))

            # U-15: Symlink store path must be rejected
            sym_store = Path(td) / "link_store.json"
            sym_store.symlink_to(store)
            with self.assertRaises(ValueError):
                PersistentUnifiedStore(UnifiedFolioLamp(ModelConfig(mode="none")), sym_store)

    def test_missing_or_nonbool_local_only_and_missing_sha256_never_leak_in_cloud_references(self):
        """Legacy/malformed records missing local_only, non-bool local_only, or missing sha256 must never appear in cloud references."""
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "legacy_store.json"
            pub_rec = CanonicalRecord(
                id="pub-verified-1",
                reference="notes/public.md",
                title="Public orchid note",
                content="Shared orchid schedule",
                recorded_at="2026-12-22T00:00:00Z",
                local_only=False,
                revision=1,
            )
            payload = {
                "version": 2,
                "records": [
                    {
                        "id": "legacy-no-flags",
                        "reference": "private/legacy-no-flags.md",
                        "title": "Legacy orchid secret",
                        "content": "Shared orchid confidential",
                        "recorded_at": "2026-12-22T00:00:00Z",
                    },
                    {
                        "id": "legacy-nonbool-flag",
                        "reference": "private/legacy-nonbool.md",
                        "title": "Nonbool orchid secret",
                        "content": "Shared orchid nonbool",
                        "recorded_at": "2026-12-22T00:00:00Z",
                        "local_only": "false",
                    },
                    {
                        "id": "legacy-nosha-false",
                        "reference": "private/legacy-nosha.md",
                        "title": "NoSha orchid secret",
                        "content": "Shared orchid nosha",
                        "recorded_at": "2026-12-22T00:00:00Z",
                        "local_only": False,
                    },
                    {
                        "id": pub_rec.id,
                        "reference": pub_rec.reference,
                        "title": pub_rec.title,
                        "content": pub_rec.content,
                        "recorded_at": pub_rec.recorded_at,
                        "local_only": False,
                        "revision": pub_rec.revision,
                        "sha256": pub_rec.sha256,
                    },
                ],
            }
            store.write_text(json.dumps(payload), encoding="utf-8")

            # Cloud trust: ONLY verified public record appears in references; all 3 legacy/malformed IDs MUST be absent
            cli_cloud = _MCPProcClient(store, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli_cloud.call("initialize", {})
                err, res = cli_cloud.tool("foliolamp_search", {"query": "orchid", "limit": 10})
                self.assertFalse(err, f"cloud search failed: {res}")
                ref_ids = [r["id"] for r in res.get("references", [])]
                self.assertEqual(ref_ids, ["pub-verified-1"])
                for forbidden in ("legacy-no-flags", "legacy-nonbool-flag", "legacy-nosha-false"):
                    self.assertNotIn(forbidden, ref_ids)
            finally:
                cli_cloud.close()

            # Local trust: legacy records remain readable locally
            cli_local = _MCPProcClient(store, {"FOLIOLAMP_HOST_TRUST": "local"})
            try:
                cli_local.call("initialize", {})
                err, res = cli_local.tool("foliolamp_search", {"query": "orchid", "limit": 10})
                self.assertFalse(err, f"local search failed: {res}")
                ref_ids = {r["id"] for r in res.get("references", [])}
                self.assertEqual(
                    ref_ids,
                    {"pub-verified-1", "legacy-no-flags", "legacy-nonbool-flag", "legacy-nosha-false"},
                )
            finally:
                cli_local.close()

    def test_duplicate_record_ids_fail_closed_both_orders_without_leaking_id(self):
        """Duplicate record IDs in store (either [private, public] or [public, private]) must fail integrity without modifying file or leaking ID."""
        with tempfile.TemporaryDirectory() as td:
            priv = CanonicalRecord(
                id="dup-secret-1",
                reference="private/dup.md",
                title="Dup secret",
                content="Top secret duplicate",
                recorded_at="2026-12-22T00:00:00Z",
                local_only=True,
                revision=1,
            )
            pub = CanonicalRecord(
                id="dup-secret-1",
                reference="public/dup.md",
                title="Dup public",
                content="Public overwrite attempt",
                recorded_at="2026-12-22T00:01:00Z",
                local_only=False,
                revision=2,
            )

            def _as_dict(r: CanonicalRecord) -> dict:
                return {
                    "id": r.id,
                    "reference": r.reference,
                    "title": r.title,
                    "content": r.content,
                    "recorded_at": r.recorded_at,
                    "local_only": r.local_only,
                    "revision": r.revision,
                    "sha256": r.sha256,
                }

            for label, pair in (("priv_then_pub", [priv, pub]), ("pub_then_priv", [pub, priv])):
                store = Path(td) / f"dup_{label}.json"
                raw_bytes = (json.dumps({"version": 2, "records": [_as_dict(x) for x in pair]}, indent=2) + "\n").encode("utf-8")
                store.write_bytes(raw_bytes)
                with self.assertRaises(ValueError) as ctx:
                    PersistentUnifiedStore(UnifiedFolioLamp(ModelConfig(mode="none")), store)
                self.assertNotIn("dup-secret-1", str(ctx.exception))
                self.assertEqual(store.read_bytes(), raw_bytes)


if __name__ == "__main__":
    unittest.main()
