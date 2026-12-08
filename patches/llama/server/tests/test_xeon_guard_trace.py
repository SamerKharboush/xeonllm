# XeonLLM - run LLMs locally on Intel Macs with AMD GPUs
# Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""XEON_GUARD_TRACE on the patched llama-server with a real model (ticket 31): a server started
with XEON_GUARD_TRACE=1 XEON_GUARD_TRACE_INJECT=ffn_out-5 answers the first request with a 500
("engine produced non-finite logits") because the test-only injector poisons that graph node;
the armed trace on the second request logs "XEON_GUARD_TRACE first non-finite" naming a node
whose name contains the injected substring, then "XEON_GUARD_TRACE done". With XEON_GUARD_TRACE
unset a normal request logs no XEON_GUARD_TRACE line. CPU only (-ngl 0, no Metal device list).
Skipped without a model.

    XEON_TEST_MODEL=~/models/Qwen3.5-4B-Q4_K_M.gguf \\
    LLAMA_SERVER_BIN_PATH=vendor/llama.cpp/build-static/bin/llama-server \\
        python3 -I patches/llama/server/tests/test_xeon_guard_trace.py [-v]
"""

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
BINARY = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(ROOT, "vendor", "llama.cpp", "build-static", "bin",
                                                                   "llama-server")
MODEL = os.path.expanduser(os.environ.get("XEON_TEST_MODEL", ""))
HOST = "127.0.0.1"
KEEP = os.environ.get("XEON_TEST_KEEP") == "1"

PROMPT = "The capital of France is"
# a real Qwen3/Qwen3.5 graph node: src/models/qwen3.cpp and qwen35.cpp both
# cb(cur, "ffn_out", il), and llama-context.cpp names it "%s-%d" -> "ffn_out-5"
INJECT = "ffn_out-5"


def free_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def base_env(extra):
    # the CPU path the other tests use: no Metal device list / index / devices
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_", "XEON_TEST", "XEON_GUARD", "GGML_METAL_DEVICE"))}
    env.update(extra)
    return env


class Engine:
    def __init__(self, extra_env):
        self.dir = tempfile.mkdtemp(prefix="xeon-guard-trace-test-")
        self.port = free_port()
        self.extra_env = extra_env

    def start(self, seconds=180):
        env = base_env(self.extra_env)
        self.output = open(os.path.join(self.dir, "server.log"), "wb")
        self.process = subprocess.Popen(
            [BINARY, "--host", HOST, "--port", str(self.port), "--offline", "--no-ui", "--jinja", "-m", MODEL,
             "-ngl", "0", "-c", "4096", "-lv", "4"],
            stdout=self.output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.process.poll() is None:
            try:
                if self.request("GET", "/health", timeout=2)[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.3)
        raise RuntimeError("the engine did not start; its output is in " + self.output.name)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(10)
        self.output.close()
        if not KEEP:
            shutil.rmtree(self.dir, ignore_errors=True)

    def log(self):
        with open(self.output.name, errors="replace") as f:
            return f.read()

    def request(self, method, path, body=None, timeout=300):
        connection = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            connection.request(method, path, None if body is None else json.dumps(body),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
            try:
                parsed = json.loads(raw or b"null")
            except ValueError:
                parsed = raw.decode(errors="replace")
            return response.status, parsed
        finally:
            connection.close()


def completion(engine, n_predict=16):
    return engine.request("POST", "/completion",
                          {"prompt": PROMPT, "temperature": 0.0, "n_predict": n_predict, "stream": False})


@unittest.skipUnless(MODEL and os.path.exists(MODEL), "set XEON_TEST_MODEL to a GGUF model")
class TestXeonGuardTrace(unittest.TestCase):
    def test_inject_then_armed_trace_names_node(self):
        eng = Engine({"XEON_GUARD_TRACE": "1", "XEON_GUARD_TRACE_INJECT": INJECT})
        try:
            eng.start()

            # request 1: the injector poisons INJECT, the logits go non-finite, the guard fires
            status, body = completion(eng)
            self.assertEqual(status, 500, body)
            self.assertIn("non-finite logits", json.dumps(body))
            log = eng.log()
            self.assertIn("XEON_GUARD non-finite logits", log)
            self.assertIn("XEON_GUARD_TRACE_INJECT poisons", log)
            self.assertIn("XEON_GUARD_TRACE armed: the next decode is traced", log)

            # request 2: the armed trace observes every node and names the injected one first
            completion(eng)
            log = eng.log()
            first = re.search(r"XEON_GUARD_TRACE first non-finite: node=\d+ name=(\S+)", log)
            self.assertIsNotNone(first, log)
            self.assertIn(INJECT, first.group(1))
            self.assertIn("XEON_GUARD_TRACE done: nodes=", log)
            self.assertIn("XEON_GUARD_TRACE   src0 name=", log)
        finally:
            eng.stop()

    def test_no_trace_env_no_lines(self):
        eng = Engine({})
        try:
            eng.start()
            status, body = completion(eng)
            self.assertEqual(status, 200, body)
            self.assertNotIn("XEON_GUARD_TRACE", eng.log())
        finally:
            eng.stop()


if __name__ == "__main__":
    if not os.access(BINARY, os.X_OK):
        sys.exit("no llama-server at %s; build it or set LLAMA_SERVER_BIN_PATH" % BINARY)
    unittest.main()