# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""YASAKANI harness starter: an agent screen in the browser, run by the model on this PC.

It starts two programs and stops them together:

  1. `yasakani serve`  - the model on this PC, as an OpenAI-compatible server with tool calling,
  2. DeepSeek Harness  - an open-source agent program by DeepSeek (MIT license; https://github.com/deepseek-ai/deepseek-harness).
                         Its web screen is opened in the browser.  It is used unchanged; a small settings file names the local
                         server as its model and switches off everything that would send data to its maker.

The folder of the quickstart (engine, Python environment, model) is used as it is; run START.cmd of the quickstart once before
this.  That folder is looked for where START_HARNESS.cmd is, in the folder above it and in the folders next to it (or name it
with --home).  The server runs with the `yasakani` package that the quickstart installed into its `venv` (0.7.4 recommended).
Nothing of the quickstart is changed.
DeepSeek Harness is installed on first use from the npm registry (exactly the packages of dsh.package-lock.json, each checked
against its checksum).  If the PC has no Node.js 24 or newer, Node.js is fetched from nodejs.org into the harness folder.
Everything this starter adds lives in the folder "harness" next to START_HARNESS.cmd (plus the user workspace folder on Windows);
removing that folder removes the harness installation.

    python harness.py [--home DIR] [--model quality|speed|max|light|inkling2|gemma4|qwen4] [--workspace DIR] [--lang ja|en] [--no-browser]

Options for testing: --dsh-dir, --harness-dir, --pypath, --model-dir, --dll, --python, --node, --own-node, --node-url,
--npm-cache, --engine-port, --web-port, --selftest, --minutes, --stop-file, --any-os.
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from yasakani import harness_runtime as _hr
except ImportError:
    _hr = None

try:
    from yasakani import models_catalog as _mc
except ImportError:
    _mc = None

_HARNESS_CATALOG = _mc.build_harness_projection() if _mc is not None else None

HARNESS_VERSION = "0.7.4"
DSH_PACKAGE = "@deepseek-ai/dsh"
DSH_VERSION = "0.2.1-rc.2"                       # the version all tests were run with
DSH_SOURCE = "https://github.com/deepseek-ai/deepseek-harness"
REPO_URL = "https://github.com/yasakani-dev/yasakani"
SUPPORT_URL = "https://camp-fire.jp/projects/992233/view"
NODE_MIN = 24                                    # the major version the tests were run with; an older one on the PC is not used
NODE_VERSION = "v24.16.0"                        # LTS; the version of the tests.  Fetched only when the PC has no Node.js of NODE_MIN or newer
NODE_ZIP = "node-%s-win-x64.zip" % NODE_VERSION
NODE_URL = "https://nodejs.org/dist/%s/%s" % (NODE_VERSION, NODE_ZIP)
NODE_SHA256 = "edaca9bd58ec8e92037dac4e877d52f6b8f430b81c18b57e264b4e2fb111cd56"   # from the release post of nodejs.org for this version
THINKING = "high"                                # how much a new session thinks: off, low, medium or high (high = the model's longest
                                                 # setting; the screen can change it)
MAX_OUTPUT = 98304                               # tokens one reply may take, thinking included (the harness asks the server for this many)
THINKING_BUDGET = 49152                          # a thinking longer than this is closed by the server and the model goes on to the answer
LOOP_MAX = 3
LOOP_MODELS = _HARNESS_CATALOG["LOOP_MODELS"] if _HARNESS_CATALOG else ("quality", "speed", "max", "light")
LOOP_FILE = _HARNESS_CATALOG["LOOP_FILE"] if _HARNESS_CATALOG else "ckpt_200.safetensors"
LOOP_FILE_QWEN4 = _HARNESS_CATALOG["LOOP_FILE_QWEN4"] if _HARNESS_CATALOG else "ckpt_best.safetensors"
LOOP_CACHE_SUBDIR = ("loop_adapters", "v3.1")
LOOP_CACHE_SUBDIRS_QWEN4 = (("loop_adapters", "qwen4_v2.2"), ("loop_adapters", "qwen4_v1.0"), ("loop_adapters", "qwen4"))
LOOP_QWEN4_DIR_CANDIDATES = (
    _HARNESS_CATALOG["LOOP_QWEN4_DIR_CANDIDATES"]
    if _HARNESS_CATALOG
    else (
        LOOP_FILE_QWEN4,
        "ckpt_best_alesha_v3.safetensors",
        "loop_adapter_mlx.safetensors",
    )
)
LOOP_ENV_KEYS = (
    "YASAKANI_LOOP",
    "YASAKANI_LOOP_ADAPTER",
    "YASAKANI_Q4_LOOP_ADAPTER",
    "YASAKANI_LOOP_OMEGA",
    "YASAKANI_LOOP_THINK_ONLY",
    "YSKN_LOOP_ADAPTER",
    "YSKN_Q4_LOOP_ADAPTER",
    "YSKN_LOOP_PASSES",
    "YSKN_LOOP_OMEGA",
    "YSKN_LOOP_THINK_ONLY",
)
QWEN4_ARCH = _HARNESS_CATALOG["QWEN4_ARCH"] if _HARNESS_CATALOG else "qwen4_moe"
QWEN4_CONTAINER_MAGICS = (b"YQK4", b"YQ4\x00")
QWEN4_VISION_MAGIC = b"YQV4"
MODEL_ORDER = _HARNESS_CATALOG["MODEL_ORDER"] if _HARNESS_CATALOG else ("quality", "speed", "max", "light", "inkling2", "gemma4", "qwen4")
MODEL_IDS = (
    dict(_HARNESS_CATALOG["MODEL_IDS"])
    if _HARNESS_CATALOG
    else {
        "quality": "qwen3.8-27b-quality",
        "speed": "qwen3.8-27b-speed",
        "max": "qwen3.8-27b-max",
        "light": "qwen3.8-27b-light",
        "inkling2": "inkling-2-mini-quality",
        "gemma4": "gemma-4-31b-it-3bit",
        "qwen4": "qwen4-35b-a3b",
    }
)
COMPACT_HEADROOM = 65536                         # DeepSeek Harness default headroom; scaled down automatically when ctx <= 104025
COMPACT_HEADROOM_CTX_LIMIT = 104025              # smallest context where DSH default headroomTokens=65536 leaves positive pressure margin
MAX_RELAY_BODY = _hr.MAX_BODY if _hr is not None else (_HARNESS_CATALOG["MAX_BODY"] if _HARNESS_CATALOG else 64 * 1024 * 1024)
MAX_BODY = MAX_RELAY_BODY                        # alias matching server.MAX_BODY (64 MiB)
DSH_STREAM_IDLE_TIMEOUT_MS = 900000              # 15 min idle watchdog (dsh-llm-pi-ai profile.streamIdleTimeoutMs; default 300s)
RELAY_POLL_INTERVAL = _hr.RELAY_POLL_INTERVAL if _hr is not None else 0.5
RELAY_BACKEND_TIMEOUT = _hr.RELAY_BACKEND_TIMEOUT if _hr is not None else 1800.0
FORWARDED_RESPONSE_HEADERS = (
    _hr.FORWARDED_RESPONSE_HEADERS
    if _hr is not None
    else (
        "Retry-After",
        "Cache-Control",
        "X-Content-Type-Options",
        "Referrer-Policy",
        "X-Frame-Options",
    )
)

PATCH = """# Written by the YASAKANI harness starter at every start - changes made here are lost.
# The local YASAKANI server is the model provider of the DeepSeek Harness.
- id: llm-pi-ai
  config:
    providers:
      yasakani:
        displayName: YASAKANI (this PC)
        api: openai-completions
        baseURL: http://127.0.0.1:{engine_port}/v1
        apiKeyEnv: YASAKANI_API_KEY
        streamIdleTimeoutMs: 900000
        compat:
          supportsStore: false
          supportsDeveloperRole: false
          supportsReasoningEffort: true
          supportsUsageInStreaming: true
          maxTokensField: max_tokens
          thinkingFormat: qwen
{reasoning}        models:
{models}- id: agent-default-model
  config:
    provider: yasakani
    model: {model_id}
{effort}# no extra model request for the title of a session - the first words of the first message are used
- id: session-title-llm
  disabled: true
# nothing is sent to DeepSeek or external registries: OTel telemetry, product analytics, feedback buttons, session-log upload,
# package inventory upload, DeepSeek account login/Feishu form, DeepSeek cloud LLM/search providers, and npm plugin manager are disabled
- id: otel
  disabled: true
- id: session-telemetry-otel
  disabled: true
- id: desktop-product-telemetry
  disabled: true
- id: product-analytics
  disabled: true
- id: message-feedback
  disabled: true
- id: ui-message-feedback
  disabled: true
- id: command-feedback
  disabled: true
- id: session-log-deepseek
  disabled: true
- id: ui-settings-session-log
  disabled: true
- id: plugin-package-inventory-deepseek
  disabled: true
- id: ui-settings-account
  disabled: true
- id: account-controller
  disabled: true
- id: deepseek-account
  disabled: true
- id: llm-deepseek
  disabled: true
- id: llm-deepseek-account
  disabled: true
- id: web-search-deepseek
  disabled: true
- id: web-deepseek-api
  disabled: true
- id: ui-settings-web-search
  disabled: true
- id: ui-plugin-manager
  disabled: true
- id: plugin-manager
  disabled: true
# the first work folder uses the configured workspace directory, not under the user's Documents
- id: workspace-controller
  config:
    documentsDirectory: '{documents}'
"""

MODEL_ENTRY = """          - id: {id}
            name: '{name}'
            contextWindow: {context}
            maxTokens: {max_output}
            input:
{inputs}            reasoningEfforts:
              'off':
              low: low
              medium: medium
              high: xhigh
"""

PATCH_JA = """# the Japanese language pack: a small client plugin of YASAKANI, through the documented addLanguage / register interface
- insert:
    - id: yasakani-dsh-ja
      name: yasakani-dsh-ja
"""

T = {
    "banner": {"ja": "YASAKANI ハーネス {v}", "en": "YASAKANI harness {v}"},
    "what": {
        "ja": "この PC のモデルが動かす「エージェントの画面」をブラウザーで開きます。\n"
              "画面は DeepSeek Harness（DeepSeek 社が MIT ライセンスで公開しているソフト。{src}）を、そのまま使っています。\n"
              "日本語の表示は、YASAKANI が足した部品です。\n"
              "YASAKANI は DeepSeek 社とは関係のない個人の開発で、この組み合わせは公式の物ではありません。",
        "en": "This opens an agent screen in your browser, run by the model on this PC.\n"
              "The screen is DeepSeek Harness (open-source software by DeepSeek, MIT license; {src}), used unchanged;\n"
              "a Japanese language pack is added by YASAKANI.\n"
              "YASAKANI is an independent project, not affiliated with DeepSeek; this combination is not an official product."},
    "s_setup": {"ja": "準備を確かめています", "en": "Checking the setup"},
    "no_setup": {
        "ja": "エンジンとモデルが見つかりません。先に、クイックスタート（yasakani-quickstart の START.cmd）を最後まで済ませてください。\n"
              "探した場所：{p} と、その上のフォルダー、となりのフォルダー\n"
              "別の場所に入れたときは、START_HARNESS.cmd --home そのフォルダー で指定できます。",
        "en": "The engine and a model were not found. Run the quickstart (START.cmd of yasakani-quickstart) to the end first.\n"
              "Looked in: {p}, the folder above it and the folders next to it\n"
              "If it is somewhere else: START_HARNESS.cmd --home THAT_FOLDER"},
    "bad_model": {
        "ja": "指定されたモデルが見つかりません：{m}",
        "en": "The requested model was not found: {m}"},
    "home_is": {"ja": "クイックスタートの場所：{p}", "en": "Quickstart folder: {p}"},
    "no_tools": {"ja": "クイックスタートの Python パッケージが古いか見つかりません。先に START.cmd を実行して最新の版にしてください。",
                 "en": "The quickstart Python package is missing or outdated. Run START.cmd first to update it."},
    "m_quality": {"ja": "品質モデル", "en": "quality model"},
    "m_speed": {"ja": "最速モデル", "en": "fastest model"},
    "m_max": {"ja": "最高品質モデル", "en": "max-quality model"},
    "m_light": {"ja": "軽量モデル", "en": "lightweight model"},
    "m_inkling2": {"ja": "Inkling-2 Mini（試験的）", "en": "Inkling-2 Mini (experimental)"},
    "m_gemma4": {"ja": "Gemma 4 31B（3-bit・試験的）", "en": "Gemma 4 31B (3-bit, experimental)"},
    "m_qwen4": {"ja": "Qwen4-35B-A3B", "en": "Qwen4-35B-A3B"},
    "two_models": {
        "ja": "モデルが {n} 個入っています。{m}で始めます。画面のモデル名のボタンで、ほかのモデルに切り替えられます（切り替えには 10 秒ほどかかります）。",
        "en": "{n} models are installed. Starting with the {m}; the button with the model name on the screen switches between\n"
              "them (a switch takes about 10 seconds)."},
    "switching": {"ja": "[{t}] モデルを切り替えています：{a} → {b} …", "en": "[{t}] Switching the model: {a} -> {b} ..."},
    "switched": {"ja": "[{t}] 切り替わりました（{s:.0f} 秒）。", "en": "[{t}] Switched ({s:.0f} s)."},
    "switch_fail": {"ja": "[{t}] {b}を読み込めませんでした。{a}に戻します。記録：{p}",
                    "en": "[{t}] The {b} could not be loaded; going back to the {a}. Log: {p}"},
    "loop_no_adapter": {
        "ja": "注意：--loop {p} が指定されましたが、LOOPthinking アダプター（{f}）が見つからないため通常モード（1 パス）で起動します。\n"
              "  --loop-adapter でファイルを指定するか、<モデルフォルダー>/loop_adapter/ または {c} に置いてください。",
        "en": "Warning: --loop {p} was requested, but the LOOPthinking adapter ({f}) was not found; starting in standard 1-pass mode.\n"
              "  Pass --loop-adapter PATH, or place it in <model-dir>/loop_adapter/ or {c}."},
    "loop_unsupported": {
        "ja": "注意：--loop {p} は Qwen3.8-27B / Qwen4-35B-A3B 専用です。{m} には適用せず通常モードで起動します。",
        "en": "Warning: --loop {p} is for Qwen3.8-27B / Qwen4-35B-A3B only; ignoring it for {m}."},
    "ws_migrated": {
        "ja": "サンドボックス権限対応のため作業フォルダーを {p} へ移行しました。",
        "en": "Migrated the workspace folder to {p} for Windows sandbox write permissions."},
    "busy": {
        "ja": "YASAKANI のサーバーが、すでに動いています（ポート {n}）。モデルを 2 つ読み込むと GPU のメモリが足りなくなります。\n"
              "そちら（START.cmd の窓など）を閉じてから、もう一度起動してください。",
        "en": "A YASAKANI server is already running (port {n}). The GPU memory is not enough for two models.\n"
              "Close it (the START.cmd window, for example) and start this again."},
    "node_get": {
        "ja": "この PC には Node.js {n} 以上がありません（DeepSeek Harness を動かすのに使います）。\n"
              "Node.js {v} を公式サイトから取ってきて、このフォルダーの中（{p}）だけに置きます。PC 全体には入れません。\n  {u}",
        "en": "This PC has no Node.js {n} or later (DeepSeek Harness runs on it).\n"
              "Node.js {v} will be fetched from its official site and put into this folder only ({p}); nothing is installed system-wide.\n  {u}"},
    "node_q": {"ja": "取ってきますか？ [Y/n] ", "en": "Fetch it? [Y/n] "},
    "node_fail": {"ja": "Node.js を取ってこられませんでした：{e}\nhttps://nodejs.org から Node.js {n} 以上を入れてから、もう一度起動してください。",
                  "en": "Node.js could not be fetched: {e}\nInstall Node.js {n} or later from https://nodejs.org and start this again."},
    "node_sha_bad": {"ja": "取ってきたファイルのチェックサムが合いません（使いません）。\n  期待：{e}\n  実際：{a}",
                     "en": "The checksum of the fetched file does not match (it is not used).\n  expected: {e}\n  actual:   {a}"},
    "node_sha_ok": {"ja": "チェックサムは合っています。", "en": "The checksum matches."},
    "node_own": {"ja": "（このフォルダーの中の Node.js を使います）", "en": "(using the Node.js inside this folder)"},
    "node_is": {"ja": "Node.js {v}", "en": "Node.js {v}"},
    "no_dsh": {"ja": "DeepSeek Harness がまだ入っていません（{p}）。", "en": "DeepSeek Harness is not installed yet ({p})."},
    "dsh_get": {
        "ja": "DeepSeek Harness {v} を、公式の配布元（npm）から入れます。\n"
              "約 600 個のパッケージ、約 730 MB。このフォルダーの中（{p}）に入ります。1 個ずつチェックサムを確かめます。",
        "en": "DeepSeek Harness {v} will be installed from its official source (npm).\n"
              "About 600 packages, about 730 MB, into this folder ({p}). Every package is checked against its checksum."},
    "dsh_q": {"ja": "入れますか？ [Y/n] ", "en": "Install it? [Y/n] "},
    "dsh_no_files": {"ja": "入れるための一覧（dsh.package.json・dsh.package-lock.json）が、このフォルダーにありません。",
                     "en": "The lists for the installation (dsh.package.json, dsh.package-lock.json) are missing in this folder."},
    "dsh_no_npm": {"ja": "npm が見つかりません（Node.js と一緒に入ります）。", "en": "npm was not found (it comes with Node.js)."},
    "dsh_working": {"ja": "  入れています… {s:.0f} 秒", "en": "  installing ... {s:.0f} s"},
    "dsh_fail": {"ja": "入れられませんでした（終了コード {c}）。記録：{p}", "en": "The installation failed (exit code {c}). Log: {p}"},
    "dsh_done": {"ja": "入りました（{s:.0f} 秒）。", "en": "Installed ({s:.0f} s)."},
    "dsh_is": {"ja": "DeepSeek Harness {v}", "en": "DeepSeek Harness {v}"},
    "dsh_other": {"ja": "（試験したのは {t} です。別の版では動きが違うかもしれません）", "en": "(tested with {t}; another version may behave differently)"},
    "model_is": {"ja": "モデル：{m}", "en": "Model: {m}"},
    "s_server": {"ja": "モデルを読み込んでいます（1 分ほどかかることがあります）", "en": "Loading the model (this can take a minute)"},
    "server_fail": {"ja": "サーバーを起動できませんでした。記録：{p}", "en": "The server did not start. Log: {p}"},
    "server_ok": {"ja": "サーバーの準備ができました（{s:.0f} 秒）", "en": "The server is ready ({s:.0f} s)"},
    "s_dsh": {"ja": "エージェントの画面を起動しています", "en": "Starting the agent screen"},
    "screen_fail": {"ja": "画面を起動できませんでした。記録：{p}", "en": "The screen did not start. Log: {p}"},
    "open": {"ja": "ブラウザーが開きます。開かないときは、次のアドレスを開いてください：",
             "en": "Your browser opens now. If it does not, open this address:"},
    "open_manual": {"ja": "次のアドレスをブラウザーで開いてください：", "en": "Open this address in your browser:"},
    "notes": {
        "ja": "・画面の言葉は、ブラウザーの言語に合わせて日本語か英語になります（設定の「言語」で変えられます）。\n"
              "・モデルとのやりとりは、この PC の中だけで行われます。開発元への送信（評価ボタン、記録のアップロード、プラグイン検索）は切ってあります。\n"
              "  ただし、モデルに Web のページを取りに行かせると、その通信は外に出ます。\n"
              "・入力欄の下の「読み取り専用／作業フォルダーへの書き込み」で、モデルがファイルを書きかえてよいかを選べます。\n"
              "・考える量は、入力欄の下のモデル名のボタン →「思考量」で変えられます（最初は {th}。high がいちばん長く考える設定です）。\n"
              "・画面に出る速さ（tok/s）は DeepSeek Harness が計算した値で、YASAKANI の測定とは数え方が違います。\n"
              "  速さは、クイックスタートの「速さを測る」で確かめてください。",
        "en": "- The screen follows the language of your browser: Japanese or English (Settings, Language, changes it).\n"
              "- Everything between the screen and the model stays on this PC. Sending to the maker of the screen (feedback buttons,\n"
              "  upload of session logs, plugin registry lookups) is switched off.  If you let the model fetch a web page, that request does leave the PC.\n"
              "- \"Read Only / Workspace Write\" under the message box decides whether the model may change files.\n"
              "- How much the model thinks is set with the button that shows the model name, under the message box (it starts at {th};\n"
              "  high is the model's longest setting).\n"
              "- The speed on the screen (tok/s) is computed by DeepSeek Harness and is not counted the way YASAKANI measures.\n"
              "  Use \"measure the speed\" of the quickstart for that."},
    "limit": {"ja": "・1 回の返事は {mo:,} トークンまで（考える分も含みます）。", "en": "- One reply may take up to {mo:,} tokens, thinking included."},
    "budget": {"ja": "・考える量が {tb:,} トークンを超えると、そこで切り上げて答えに進みます。",
               "en": "- A thinking longer than {tb:,} tokens is closed there and the model goes on to the answer."},
    "support": {"ja": "YASAKANI は個人が開発しています。役に立ったら、支援をお願いします：{u}",
                "en": "YASAKANI is developed by one person. If it is useful to you, please consider supporting it: {u}"},
    "stop_how": {"ja": "終わるときは、この窓で Ctrl+C を押してください。", "en": "To stop, press Ctrl+C in this window."},
    "stopping": {"ja": "止めています…", "en": "Stopping ..."},
    "stopped": {"ja": "止まりました。", "en": "Stopped."},
    "ended": {"ja": "{w} が終わりました（終了コード {c}）。記録：{p}", "en": "{w} ended (exit code {c}). Log: {p}"},
    "selftest": {"ja": "自己点検", "en": "Self-test"},
    "not_windows": {"ja": "Windows 専用です。", "en": "This runs on Windows only."},
    "bad_path": {"ja": "フォルダーの名前に日本語などが入っていると動きません：{p}", "en": "The folder name must be plain ASCII: {p}"},
}
if _HARNESS_CATALOG:
    T.update(_HARNESS_CATALOG["T_MODELS"])


class Ui:
    def __init__(self, lang):
        self.lang = "ja" if lang == "ja" else "en"

    def t(self, key, **kw):
        return T[key][self.lang].format(**kw)

    def say(self, key, **kw):
        print(self.t(key, **kw), flush=True)

    def step(self, i, n, key):
        print("\n[%d/%d] %s" % (i, n, self.t(key)), flush=True)


def ui_language():
    try:
        import ctypes
        return "ja" if (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x11 else "en"
    except Exception:  # noqa: BLE001
        return "en"


def _read_magic4(path):
    try:
        with open(path, "rb") as fh:
            return fh.read(4)
    except OSError:
        return b""


def read_model_meta(folder):
    """Read yasakani.json in `folder`, returning an empty dict if missing or invalid."""
    if not folder:
        return {}
    mf = os.path.join(folder, "yasakani.json")
    if not os.path.isfile(mf):
        return {}
    try:
        with open(mf, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def is_qwen4_dir(folder, meta=None):
    """True when `folder` is a Qwen4-35B-A3B model folder (yasakani.json, config.json, YQK4/YQ4 magic, or qwen4 weights + .ple4/.ple8)."""
    if not folder or not os.path.isdir(folder):
        return False
    if meta is None:
        meta = read_model_meta(folder)
    if isinstance(meta, dict):
        arch = str(meta.get("architecture") or meta.get("arch") or "").lower()
        if arch == QWEN4_ARCH:
            return True
        if arch:
            return False
    cf = os.path.join(folder, "config.json")
    if os.path.isfile(cf):
        try:
            with open(cf, encoding="utf-8") as fh:
                cfg = json.load(fh)
            if isinstance(cfg, dict):
                mt = str(cfg.get("model_type") or "").lower()
                tcfg = cfg.get("text_config")
                tmt = str(tcfg.get("model_type") or "").lower() if isinstance(tcfg, dict) else ""
                if mt in (QWEN4_ARCH, "qwen4_moe_text") or tmt in (QWEN4_ARCH, "qwen4_moe_text"):
                    return True
        except (OSError, ValueError):
            pass
    has_qwen4_weights = False
    has_ple = False
    try:
        for fn in sorted(os.listdir(folder)):
            low = fn.lower()
            full = os.path.join(folder, fn)
            if not os.path.isfile(full):
                continue
            if low.endswith(".yskn") or low.endswith(".yq4"):
                magic = _read_magic4(full)
                if magic in QWEN4_CONTAINER_MAGICS:
                    return True
                if magic not in (b"YQD2", b"YQV4") and "qwen4" in low and not any(ex in low for ex in ("draft", "mtp", "vision")):
                    has_qwen4_weights = True
            elif low.endswith(".ple4") or low.endswith(".ple8"):
                has_ple = True
    except OSError:
        pass
    return has_qwen4_weights and has_ple


def is_model_dir(folder):
    """True when `folder` is a recognized YASAKANI model folder (yasakani.json or Qwen4 container)."""
    if not folder or not os.path.isdir(folder):
        return False
    return os.path.isfile(os.path.join(folder, "yasakani.json")) or is_qwen4_dir(folder)


def detect_model_family(folder, hint=None):
    """Detect actual model family for `folder`: 'qwen4', 'gemma4', 'inkling2', or Qwen3.8 key/family."""
    meta = read_model_meta(folder) if folder else {}
    if is_qwen4_dir(folder, meta=meta):
        return "qwen4"
    arch = str(meta.get("architecture") or meta.get("arch") or "").lower()
    if arch == "gemma4":
        return "gemma4"
    if arch == "inkling2" or "inkling" in arch:
        return "inkling2"
    if arch == QWEN4_ARCH:
        return "qwen4"
    mid = str(meta.get("model_id") or "").lower()
    if "gemma-4" in mid or "gemma4" in mid:
        return "gemma4"
    if "inkling" in mid:
        return "inkling2"
    if "qwen4" in mid:
        return "qwen4"
    if folder and os.path.isdir(folder):
        cf = os.path.join(folder, "config.json")
        if os.path.isfile(cf):
            try:
                with open(cf, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                if isinstance(cfg, dict):
                    mt = str(cfg.get("model_type") or "").lower()
                    tcfg = cfg.get("text_config")
                    tmt = str(tcfg.get("model_type") or "").lower() if isinstance(tcfg, dict) else ""
                    for cand in (mt, tmt):
                        if "qwen4" in cand:
                            return "qwen4"
                        if "gemma4" in cand:
                            return "gemma4"
                        if "inkling" in cand:
                            return "inkling2"
            except (OSError, ValueError):
                pass
        try:
            for fn in os.listdir(folder):
                low = fn.lower()
                if low.startswith("gemma4_") and low.endswith(".yskn"):
                    return "gemma4"
                if low.startswith("inkling_2_") and low.endswith(".yskn"):
                    return "inkling2"
        except OSError:
            pass
    if hint in ("gemma4", "inkling2", "qwen4"):
        return hint
    if hint in LOOP_MODELS:
        return hint
    if hint and str(hint).lower().startswith("qwen4"):
        return "qwen4"
    if folder:
        base = os.path.basename(os.path.abspath(folder)).lower()
        if "gemma4" in base or "gemma-4" in base:
            return "gemma4"
        if "inkling" in base:
            return "inkling2"
        if "qwen4" in base:
            return "qwen4"
    return "qwen38"


def is_loop_capable_dir(folder, hint=None):
    """LOOPthinking (--loop / --loop-adapter) is supported for Qwen3.8-27B and Qwen4-35B-A3B model folders."""
    fam = detect_model_family(folder, hint=hint)
    return fam in LOOP_MODELS or fam in ("qwen38", "qwen4")


def has_vision_sidecar(folder):
    """True when `folder` carries an Inkling-2 or Qwen4 vision sidecar (or shared/embedded vision tower)."""
    if not folder or not os.path.isdir(folder):
        return False
    for name in ("inkling_2_mini_vision.yskn", "qwen4_vision_q8.yskn"):
        if os.path.isfile(os.path.join(folder, name)):
            return True
    meta = read_model_meta(folder)
    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    vis = files.get("vision")
    if isinstance(vis, str) and vis and os.path.isfile(os.path.join(folder, vis)):
        return True
    top_vis = meta.get("vision")
    if isinstance(top_vis, dict):
        vfn = top_vis.get("file")
        if isinstance(vfn, str) and vfn and os.path.isfile(os.path.join(folder, vfn)):
            return True
    elif isinstance(top_vis, str) and top_vis and os.path.isfile(os.path.join(folder, top_vis)):
        return True
    try:
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(".yskn"):
                full = os.path.join(folder, fn)
                if os.path.isfile(full) and _read_magic4(full) == QWEN4_VISION_MAGIC:
                    return True
    except OSError:
        pass
    # Qwen4 shared sidecar directory (../qwen4_shared or ../../qwen4_shared)
    fam = detect_model_family(folder)
    if fam == "qwen4":
        abs_dir = os.path.abspath(folder)
        for sd in (
            os.path.join(os.path.dirname(abs_dir), "qwen4_shared"),
            os.path.join(os.path.dirname(os.path.dirname(abs_dir)), "qwen4_shared"),
        ):
            if os.path.isfile(os.path.join(sd, "qwen4_vision_q8.yskn")):
                return True
    # Inkling-2 HF safetensors folder with embedded vision tower (config.json has vision_config)
    w_meta = meta.get("weights") if isinstance(meta.get("weights"), dict) else {}
    has_yskn = False
    try:
        has_yskn = any(fn.lower().endswith(".yskn") for fn in os.listdir(folder))
    except OSError:
        has_yskn = False
    if fam == "inkling2" and (w_meta.get("format") == "hf-safetensors" or (not meta and not has_yskn)):
        cfg_path = os.path.join(folder, "config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                if isinstance(cfg, dict) and isinstance(cfg.get("vision_config"), dict) and cfg["vision_config"]:
                    return True
            except (OSError, ValueError):
                pass
    return False


def model_inputs(folder):
    return "              - text\n              - image\n" if has_vision_sidecar(folder) else "              - text\n"


def model_id_for_dir(m_key, folder):
    """OpenAI model id for a discovered model directory."""
    if m_key in MODEL_IDS and m_key != "qwen4":
        return MODEL_IDS[m_key]
    meta = read_model_meta(folder)
    mid = str(meta.get("model_id") or "").strip()
    if mid:
        return mid
    if folder:
        base = os.path.basename(os.path.abspath(folder))
        if base.lower().startswith("qwen4"):
            return base
    return MODEL_IDS.get(m_key, m_key or "qwen3.8-27b")


def model_short_name(ui, m_key, folder=None):
    """Short human display name for switch messages and banners."""
    if ("m_" + str(m_key)) in T:
        return ui.t("m_" + str(m_key))
    fam = detect_model_family(folder, hint=m_key)
    if fam == "qwen4":
        base = os.path.basename(os.path.abspath(folder)) if folder else str(m_key)
        if base.lower() in ("qwen4", "qwen4_35b_a3b", "qwen4-35b-a3b"):
            return ui.t("m_qwen4")
        return "%s (%s)" % (ui.t("m_qwen4"), base)
    if ("m_" + fam) in T:
        return ui.t("m_" + fam)
    return str(m_key)


def model_label(ui, m_key, folder=None):
    """Full display label shown in the DeepSeek Harness model picker."""
    fam = detect_model_family(folder, hint=m_key)
    if fam == "qwen4":
        return "%s (YASAKANI)" % model_short_name(ui, m_key, folder)
    if fam in ("inkling2", "gemma4"):
        return "%s (YASAKANI)" % ui.t("m_" + fam)
    if m_key in LOOP_MODELS:
        return "Qwen3.8-27B %s (YASAKANI)" % ui.t("m_" + m_key)
    return "YASAKANI (%s)" % (m_key or fam)


def model_context_window(m_key, folder, loaded_health=None):
    """Compute a model's own contextWindow (never propagating another model's 32K/64K context)."""
    if isinstance(loaded_health, dict):
        hctx = loaded_health.get("max_context_tokens")
        try:
            if hctx and int(hctx) > 0:
                return int(hctx)
        except (TypeError, ValueError):
            pass
    meta = read_model_meta(folder)
    for field in ("max_ctx", "max_context_tokens"):
        val = meta.get(field)
        try:
            if val and int(val) > 0:
                return int(val)
        except (TypeError, ValueError):
            pass
    fam = detect_model_family(folder, hint=m_key)
    if fam == "inkling2":
        return 32768
    if fam == "gemma4":
        return 65536
    if fam == "qwen4":
        low = (os.path.basename(os.path.abspath(folder)) if folder else str(m_key or "")).lower()
        if "12gb" in low or "speed-light" in low or "p4" in low:
            return 131072
        if "32gb" in low or "24gb" in low or "max-quality" in low or "high-quality" in low or "p1" in low or "p2" in low:
            return 1048576
        return 262144
    return 262144


def calc_max_output(ctx, max_output_cap=MAX_OUTPUT):
    """Single source of truth for per-model max output tokens (used for both console display and YAML)."""
    ctx = max(1024, int(ctx))
    cap = max(1, int(max_output_cap))
    raw = (ctx - min(COMPACT_HEADROOM, ctx // 2)) // 2
    if ctx < 8192:
        return max(512, min(cap, max(raw, ctx // 4), ctx // 2))
    return max(4096, min(cap, raw))


def calc_thinking_budget(requested_budget, max_output):
    """Scale thinking budget below max_output so thinking closes cleanly before max_tokens cut-off."""
    req = max(0, int(requested_budget))
    if req == 0:
        return 0
    mo = max(1, int(max_output))
    if mo <= req:
        return max(1024, mo // 2) if mo >= 2048 else max(1, mo // 2)
    return req


def calc_compact_headroom(ctx, max_output):
    """Compute compaction-basic headroomTokens that satisfies resolveCompactSpec for any context window."""
    ctx = max(1024, int(ctx))
    if ctx > COMPACT_HEADROOM_CTX_LIMIT:
        return COMPACT_HEADROOM
    mo = max(1, int(max_output))
    msg_budget = max(2, ctx - mo)
    retain = int(msg_budget * 0.16)
    safe_cap = max(1, (msg_budget - retain) // 2)
    return max(1, min(COMPACT_HEADROOM, ctx // 4, safe_cap))


_SAFE_YAML_ID_RE = re.compile(r"^[A-Za-z0-9._/@+-]+$")


def yaml_safe_scalar(name):
    """Safely format a YAML scalar (tool/model id or name), falling back to ``json.dumps`` for any special chars."""
    s = str(name)
    if s and _SAFE_YAML_ID_RE.match(s) and s.lower() not in ("true", "false", "null", "yes", "no", "on", "off", "~"):
        return s
    return json.dumps(s, ensure_ascii=False)


def _format_compaction_config_lines(indent, default_headroom, policies):
    lines = ["%sconfig:\n" % indent, "%s  headroomTokens: %d\n" % (indent, default_headroom)]
    if policies:
        lines.append("%s  modelPolicies:\n" % indent)
        for mid, hr in policies:
            lines.append("%s    - provider: yasakani\n" % indent)
            lines.append("%s      model: %s\n" % (indent, yaml_safe_scalar(mid)))
            lines.append("%s      headroomTokens: %d\n" % (indent, hr))
    return "".join(lines)


def build_compaction_patch(listed_models, dsh_dir=None):
    """Build Cordis patch entries configuring `compaction-basic` whenever any model has ctx <= 104025.

    Patches BOTH the top-level `compaction-basic` row (for non-preset/base profiles) AND each active
    `dsh-web-app` preset (`preset-standard`, `preset-ptc`, `preset-minimal`, `preset-cordis`) so that
    Cordis web sessions actually receive the proportional `headroomTokens` without breaking preset merging.
    """
    small = []
    all_hr = []
    for mid, _name, _fld, ctx, mo in listed_models:
        hr = calc_compact_headroom(ctx, mo)
        all_hr.append(hr)
        if int(ctx) <= COMPACT_HEADROOM_CTX_LIMIT:
            small.append((mid, hr))
    if not small:
        return ""
    default_hr = COMPACT_HEADROOM if any(int(ctx) > COMPACT_HEADROOM_CTX_LIMIT for _, _, _, ctx, _ in listed_models) else min(all_hr)
    policies = [(mid, hr) for mid, hr in small if hr != default_hr] if len(listed_models) > 1 else []
    if len(listed_models) == 1:
        default_hr = small[0][1]

    blocks = [
        "# proportional compaction headroom so short-context models (<= 104,025 tokens) compact instead of failing pressure checks\n"
        "- id: compaction-basic\n" + _format_compaction_config_lines("  ", default_hr, policies)
    ]

    if dsh_dir:
        presets_dir = os.path.join(dsh_dir, "node_modules", "@deepseek-ai", "dsh-web-app", "presets")
        pat = re.compile(
            r"(?m)^([ \t]*)- id: compaction-basic\r?\n\1  name: ['\"]?@deepseek-ai/dsh-compaction-basic['\"]?\r?\n"
        )
        for fn in ("standard.patch.yml", "ptc.patch.yml", "minimal.patch.yml", "cordis.patch.yml"):
            p = os.path.join(presets_dir, fn)
            if not os.path.isfile(p):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    raw = fh.read()
            except OSError:
                continue
            m = re.search(r"(?m)^- insert:\r?\n", raw)
            if not m:
                continue
            dedented = re.sub(r"(?m)^    ", "", raw[m.end():]).replace("\r\n", "\n")
            if not dedented.endswith("\n"):
                dedented += "\n"

            def _inject(mm):
                ind = mm.group(1)
                return mm.group(0) + _format_compaction_config_lines(ind + "  ", default_hr, policies)

            patched, cnt = pat.subn(_inject, dedented, count=1)
            if cnt == 1:
                blocks.append(patched)

    return "".join(blocks)


def find_engine_dll(home, explicit_dll=None, for_qwen4=False):
    """Locate yskn_qwen4.dll (preferred for Qwen4 models) or yskn.dll."""
    q4_name = "yskn_qwen4.dll" if sys.platform == "win32" else "libyskn_qwen4.so"
    main_name = "yskn.dll" if sys.platform == "win32" else "libyskn.so"
    if explicit_dll:
        p = os.path.abspath(explicit_dll)
        if for_qwen4 and os.path.basename(p).lower() in ("yskn.dll", "libyskn.so"):
            sib = os.path.join(os.path.dirname(p), q4_name)
            if os.path.isfile(sib):
                return sib
        return p
    eng_dir = os.path.join(home, "engine")
    q4_dll = os.path.join(eng_dir, q4_name)
    main_dll = os.path.join(eng_dir, main_name)
    if for_qwen4:
        return q4_dll if os.path.isfile(q4_dll) else (main_dll if os.path.isfile(main_dll) else q4_dll)
    return main_dll if os.path.isfile(main_dll) else (q4_dll if os.path.isfile(q4_dll) else main_dll)


def _expand_loop_candidate(path_str, is_qwen4):
    """Expand a file or folder path candidate for a loop adapter into concrete file paths."""
    p = os.path.abspath(os.path.expanduser(path_str))
    if os.path.isdir(p):
        names = LOOP_QWEN4_DIR_CANDIDATES if is_qwen4 else (LOOP_FILE,)
        out = [os.path.join(p, n) for n in names]
        out.append(os.path.join(p, "loop_adapter", LOOP_FILE_QWEN4 if is_qwen4 else LOOP_FILE))
        return out
    return [p]


def find_loop_adapter(explicit=None, home=None, mdir=None):
    """Search standard local locations for the LOOPthinking adapter.

    Searches ``ckpt_best.safetensors`` for Qwen4-35B-A3B model folders (aligned with
    ``yasakani.loop_adapter.resolve_qwen4_loop_adapter``) and ``ckpt_200.safetensors``
    for Qwen3.8-27B model folders.
    """
    is_qwen4 = bool(mdir and detect_model_family(mdir) == "qwen4")
    cands = []
    if explicit:
        cands.extend(_expand_loop_candidate(explicit, is_qwen4))
    env_names = ("YASAKANI_Q4_LOOP_ADAPTER", "YSKN_Q4_LOOP_ADAPTER", "YASAKANI_LOOP_ADAPTER") if is_qwen4 else ("YASAKANI_LOOP_ADAPTER",)
    for ename in env_names:
        env_adp = (os.environ.get(ename) or "").strip()
        if env_adp:
            cands.extend(_expand_loop_candidate(env_adp, is_qwen4))
    fname = LOOP_FILE_QWEN4 if is_qwen4 else LOOP_FILE
    if mdir:
        cands.append(os.path.join(mdir, "loop_adapter", fname))
        cands.append(os.path.join(mdir, fname))
    if home:
        cands.append(os.path.join(home, "models", "loop_adapter", fname))
    cache_subdirs = LOOP_CACHE_SUBDIRS_QWEN4 if is_qwen4 else (LOOP_CACHE_SUBDIR,)
    cache_base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    if cache_base:
        exp_cache = os.path.expanduser(cache_base)
        for sub in cache_subdirs:
            cands.append(os.path.join(exp_cache, *sub, fname))
    home_cache = os.path.join(os.path.expanduser("~"), ".cache", "yasakani")
    for sub in cache_subdirs:
        cands.append(os.path.join(home_cache, *sub, fname))
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def discover_model_dirs(home, explicit_models=None):
    """Discover installed model folders: standard MODEL_ORDER entries plus Qwen4 folders under <home>/models/."""
    dirs = {}
    if explicit_models:
        for part in explicit_models.split(","):
            k, _, v = part.partition("=")
            k = k.strip()
            v = v.strip()
            if not k or not v:
                continue
            absv = os.path.abspath(v)
            if (k in MODEL_IDS or k.lower().startswith("qwen4") or is_qwen4_dir(absv)) and is_model_dir(absv):
                dirs[k] = absv
        return dirs
    for m in MODEL_ORDER:
        d = os.path.join(home, "models", m)
        if is_model_dir(d):
            dirs[m] = d
    models_root = os.path.join(home, "models")
    if os.path.isdir(models_root):
        known_norm = {os.path.normcase(os.path.abspath(p)) for p in dirs.values()}
        try:
            for fn in sorted(os.listdir(models_root)):
                if fn in dirs or fn == "loop_adapter":
                    continue
                full = os.path.join(models_root, fn)
                if not os.path.isdir(full):
                    continue
                if os.path.normcase(os.path.abspath(full)) in known_norm:
                    continue
                if (fn.lower().startswith("qwen4") or fn.lower() == "qwen4_35b_a3b") and is_model_dir(full):
                    dirs[fn] = full
                elif is_qwen4_dir(full):
                    dirs[fn] = full
        except OSError:
            pass
    return dirs


def default_workspace_dir(hdir, explicit_workspace=None, harness_dir_explicit=False):
    """Choose the default DSH workspace directory.

    On Windows, prefer a user-owned Full-Control ASCII folder (`~/yasakani_workspace`) when the home path
    is pure ASCII and neither `--workspace` nor isolated `--harness-dir` overrides it, so the Windows
    AppContainer sandbox (`SetNamedSecurityInfoW` WRITE_DAC) succeeds without Win32 error 5.
    """
    if explicit_workspace:
        return os.path.abspath(explicit_workspace)
    if harness_dir_explicit or sys.platform != "win32":
        return os.path.join(hdir, "workspace")
    try:
        cand = str(Path.home() / "yasakani_workspace")
        cand.encode("ascii")
        return os.path.abspath(cand)
    except (OSError, RuntimeError, UnicodeEncodeError):
        return os.path.join(hdir, "workspace")


def migrate_workspace_storage(dsh_home, old_root, new_root):
    """Migrate stale workspace.json paths when moving from a non-WRITE_DAC folder to `new_root`.

    Returns True if workspace.json was updated.
    """
    old_abs = os.path.abspath(old_root)
    new_abs = os.path.abspath(new_root)
    if os.path.normcase(old_abs) == os.path.normcase(new_abs):
        return False
    ws_file = os.path.join(dsh_home, "storages", "workspace.json")
    if not os.path.isfile(ws_file):
        return False
    try:
        with open(ws_file, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return False
        tables = data.get("tables") or {}
        workspaces = tables.get("workspaces") or {}
        if not isinstance(workspaces, dict):
            return False
        old_prefix = old_abs.lower().rstrip("\\/")
        changed = False
        for ws in workspaces.values():
            if not isinstance(ws, dict):
                continue
            p = ws.get("path")
            if not isinstance(p, str):
                continue
            pl = p.lower().rstrip("\\/")
            if pl == old_prefix or pl.startswith(old_prefix + "\\") or pl.startswith(old_prefix + "/"):
                rel = p[len(old_prefix):].lstrip("\\/")
                new_path = os.path.join(new_abs, rel) if rel else new_abs
                os.makedirs(new_path, exist_ok=True)
                if os.path.isdir(p):
                    try:
                        for item in os.listdir(p):
                            src = os.path.join(p, item)
                            dst = os.path.join(new_path, item)
                            if not os.path.exists(dst):
                                try:
                                    if os.path.isdir(src):
                                        shutil.copytree(src, dst)
                                    else:
                                        shutil.copy2(src, dst)
                                except OSError:
                                    pass
                    except OSError:
                        pass
                ws["path"] = new_path
                changed = True
        if changed:
            tmp = ws_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, ws_file)
            return True
    except (OSError, ValueError):
        pass
    return False


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def pick_port(preferred, avoid=()):
    for p in [preferred] + list(range(preferred + 1, preferred + 40)):
        if p not in avoid and port_is_free(p):
            return p
    raise RuntimeError("no free port near %d" % preferred)


def get_json(port, path, timeout=5):
    c = None
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        return r.status, json.loads(body.decode("utf-8")) if body[:1] in (b"{", b"[") else None
    except (OSError, ValueError, http.client.HTTPException):
        return None, None
    finally:
        if c is not None:
            try:
                c.close()
            except OSError:
                pass


def is_server_busy(port, timeout=2):
    """True if a YASAKANI server is already ready OR loading/switching on `port`."""
    status, health = get_json(port, "/health", timeout=timeout)
    if not isinstance(health, dict):
        return False
    st = health.get("status")
    return (status == 200 and st == "ok") or (status == 503 and st in ("loading", "switching"))


def stop_tree(p, graceful=False, graceful_timeout=3.0):
    if p is None or p.poll() is not None:
        return
    if graceful:
        try:
            p.terminate()
            p.wait(timeout=graceful_timeout)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
    if sys.platform == "win32":
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            p.kill()
        except OSError:
            pass
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass


def node_version(node):
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"v(\d+)\.(\d+)\.(\d+)", out)
    return (int(m.group(1)), out) if m else None


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dst):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "yasakani-harness/" + HARNESS_VERSION})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while True:
            b = r.read(1 << 18)
            if not b:
                break
            f.write(b)
            done += len(b)
            pct = int(done * 100 / total) if total else -1
            if pct != shown and (pct % 10 == 0 or pct < 0):
                shown = pct
                if total:
                    print("  %3d%%  %.1f / %.1f MB" % (pct, done / 1e6, total / 1e6), flush=True)
    os.replace(tmp, dst)


def safe_extract(zip_path, dst):
    root = os.path.abspath(dst)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            p = os.path.abspath(os.path.join(root, m.filename))
            if not (p == root or p.startswith(root + os.sep)):
                raise RuntimeError("unsafe path in zip: " + m.filename)
        z.extractall(root)


def own_node(hdir):
    """The Node.js this starter keeps inside the harness folder (None if it is not there)."""
    exe = os.path.join(hdir, "node", NODE_ZIP[:-4], "node.exe")
    return exe if os.path.isfile(exe) else None


def fetch_node(ui, hdir, yes, url=None):
    """Node.js from its official site into harness/node/, checked against the pinned checksum.  The path of node.exe, or None."""
    ui.say("node_get", n=NODE_MIN, v=NODE_VERSION, p=os.path.join(hdir, "node"), u=url or NODE_URL)
    if not yes:
        try:
            ans = input(ui.t("node_q")).strip().lower()
        except EOFError:
            ans = "n"
        if ans not in ("", "y", "yes"):
            return None
    os.makedirs(os.path.join(hdir, "downloads"), exist_ok=True)
    zpath = os.path.join(hdir, "downloads", NODE_ZIP)
    try:
        if not (os.path.isfile(zpath) and sha256_of(zpath) == NODE_SHA256):
            download(url or NODE_URL, zpath)
    except Exception as ex:  # noqa: BLE001  (network errors of any kind)
        ui.say("node_fail", e="%s: %s" % (type(ex).__name__, str(ex)[:160]), n=NODE_MIN)
        return None
    got = sha256_of(zpath)
    if got != NODE_SHA256:
        ui.say("node_sha_bad", e=NODE_SHA256, a=got)
        return None
    ui.say("node_sha_ok")
    safe_extract(zpath, os.path.join(hdir, "node"))
    return own_node(hdir)


def npm_command(node):
    """npm is a batch file on Windows; invoke npm-cli.js with node directly so spaces in paths never hit cmd /c quoting bugs."""
    node_dir = os.path.dirname(os.path.abspath(node))
    for cli in (
        os.path.join(node_dir, "node_modules", "npm", "bin", "npm-cli.js"),
        os.path.join(node_dir, "lib", "node_modules", "npm", "bin", "npm-cli.js"),
        os.path.join(os.path.dirname(node_dir), "lib", "node_modules", "npm", "bin", "npm-cli.js"),
    ):
        if os.path.isfile(cli):
            return [node, cli]
    npm = (shutil.which("npm.cmd") or shutil.which("npm")) if sys.platform == "win32" else shutil.which("npm")
    if not npm:
        return None
    npm_dir = os.path.dirname(os.path.abspath(npm))
    for cli in (
        os.path.join(npm_dir, "node_modules", "npm", "bin", "npm-cli.js"),
        os.path.join(npm_dir, "lib", "node_modules", "npm", "bin", "npm-cli.js"),
        os.path.join(os.path.dirname(npm_dir), "lib", "node_modules", "npm", "bin", "npm-cli.js"),
    ):
        if os.path.isfile(cli):
            return [node, cli]
    return ["cmd", "/c", npm] if sys.platform == "win32" else [npm]


def install_dsh(ui, here, hdir, dsh_dir, node, yes, log_path, cache=None):
    """`npm ci` in dsh_dir: exactly the packages of the lock file, each checked against its checksum.  True if installed."""
    pkg, lock = os.path.join(here, "dsh.package.json"), os.path.join(here, "dsh.package-lock.json")
    if not (os.path.isfile(pkg) and os.path.isfile(lock)):
        ui.say("dsh_no_files")
        return False
    npm = npm_command(node)
    if not npm:
        ui.say("dsh_no_npm")
        return False
    ui.say("dsh_get", v=DSH_VERSION, p=dsh_dir)
    if not yes:
        try:
            ans = input(ui.t("dsh_q")).strip().lower()
        except EOFError:
            ans = "n"
        if ans not in ("", "y", "yes"):
            return False
    os.makedirs(dsh_dir, exist_ok=True)
    shutil.copyfile(pkg, os.path.join(dsh_dir, "package.json"))
    shutil.copyfile(lock, os.path.join(dsh_dir, "package-lock.json"))
    node_dir = os.path.dirname(os.path.abspath(node))
    ienv = dict(os.environ)
    ienv["PATH"] = node_dir + (os.pathsep + ienv["PATH"] if ienv.get("PATH") else "")
    t0 = time.time()
    with open(log_path, "ab") as out:
        out.write(("\n==== %s  npm ci\n" % time.strftime("%Y-%m-%d %H:%M:%S")).encode())
        out.flush()
        p = subprocess.Popen(npm + ["ci", "--no-audit", "--no-fund", "--cache", cache or os.path.join(hdir, "npm_cache")],
                             cwd=dsh_dir, env=ienv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        while True:
            try:
                rc = p.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                ui.say("dsh_working", s=time.time() - t0)
    if rc != 0:
        ui.say("dsh_fail", c=rc, p=log_path)
        return False
    ui.say("dsh_done", s=time.time() - t0)
    return True


def copy_plugin(src, dst):
    """Our own plugin folder, copied next to the home of the screen (files are overwritten, nothing is removed)."""
    if not os.path.isdir(src):
        return False
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isfile(s):
            try:
                if os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(s):
                    with open(d, "rb") as fd, open(s, "rb") as fs:
                        same = fd.read() == fs.read()
                else:
                    same = False
            except OSError:
                same = False
            if not same:
                shutil.copyfile(s, d)
    return os.path.isfile(os.path.join(dst, "package.json"))


def post_json(port, path, obj, timeout=900):
    c = None
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("POST", path, json.dumps(obj).encode("utf-8"), {"Content-Type": "application/json"})
        r = c.getresponse()
        body = r.read()
        return r.status, json.loads(body.decode("utf-8")) if body[:1] in (b"{", b"[") else None
    except (OSError, ValueError, http.client.HTTPException):
        return None, None
    finally:
        if c is not None:
            try:
                c.close()
            except OSError:
                pass


def start_server(vpy, env, mdir, dll, port, log_path, loop_passes=1, loop_adapter=None, stop_event=None):
    """`yasakani serve` for one model folder.  Returns (process, health) once /health says ok, (process, None) if it does not."""
    senv = dict(env)
    senv["YASAKANI_MODEL_DIR"] = mdir
    senv["YASAKANI_DLL"] = dll
    if is_qwen4_dir(mdir):
        senv["YASAKANI_QWEN4_DLL"] = dll
    use_loop = bool(loop_passes and int(loop_passes) > 1 and loop_adapter and os.path.isfile(loop_adapter) and is_loop_capable_dir(mdir))
    if not use_loop:
        for lk in LOOP_ENV_KEYS:
            senv.pop(lk, None)
    cmd = [vpy, "-X", "utf8", "-u", "-m", "yasakani", "serve", "--model-dir", mdir, "--dll", dll, "--port", str(port)]
    if use_loop:
        cmd += ["--loop", str(int(loop_passes)), "--loop-adapter", loop_adapter]
    with open(log_path, "ab") as out:
        out.write(("\n==== %s  port %d  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), port, os.path.basename(mdir.rstrip("\\/")))).encode())
        out.flush()
        p = subprocess.Popen(cmd, env=senv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 900:
        if stop_event is not None and stop_event.is_set():
            stop_tree(p)
            return p, None
        status, health = get_json(port, "/health")
        if status == 200 and (health or {}).get("status") == "ok":
            return p, health
        if p.poll() is not None:
            break
        time.sleep(1)
    return p, None


def strip_unregistered_tools(parsed):
    """Remove DeepSeek cloud `web_search` tool entries while preserving local `web_fetch` and all other tools."""
    if _hr is not None:
        return _hr.strip_unregistered_tools_inplace(parsed)
    if not isinstance(parsed, dict):
        return False
    tools = parsed.get("tools")
    if not isinstance(tools, list):
        return False
    filt = [
        t for t in tools
        if not (
            isinstance(t, dict)
            and (
                (isinstance(t.get("function"), dict) and t["function"].get("name") == "web_search")
                or t.get("name") == "web_search"
            )
        )
    ]
    if len(filt) == len(tools):
        return False
    if filt:
        parsed["tools"] = filt
        tc = parsed.get("tool_choice")
        if isinstance(tc, dict) and (tc.get("function") or {}).get("name") == "web_search":
            parsed.pop("tool_choice", None)
    else:
        parsed.pop("tools", None)
        parsed.pop("tool_choice", None)
    return True


def _read_exact(rfile, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = rfile.read(n - len(buf))
        if not chunk:
            raise ValueError("truncated request body")
        buf.extend(chunk)
    return bytes(buf)


def read_http_body(rfile, headers, max_bytes=MAX_RELAY_BODY):
    """Read an HTTP/1.1 request body supporting both `Transfer-Encoding: chunked` and `Content-Length`."""
    if _hr is not None:
        return _hr.read_http_body(rfile, headers, max_body=max_bytes)
    te = (headers.get("Transfer-Encoding") or "").strip().lower()
    if te and te != "identity" and "chunked" not in te:
        raise ValueError("unsupported Transfer-Encoding")
    if "chunked" in te:
        buf = bytearray()
        while True:
            line = rfile.readline(65536)
            if not line or not line.endswith(b"\n"):
                raise ValueError("malformed chunk header")
            size_part = line.split(b";", 1)[0].strip()
            if not size_part:
                raise ValueError("empty chunk size")
            try:
                size = int(size_part, 16)
            except ValueError as ex:
                raise ValueError("invalid chunk size") from ex
            if size < 0:
                raise ValueError("negative chunk size")
            if size == 0:
                while True:
                    tr = rfile.readline(65536)
                    if tr in (b"", b"\r\n", b"\n"):
                        break
                return bytes(buf)
            if len(buf) + size > max_bytes:
                raise OverflowError("request body exceeds limit")
            buf.extend(_read_exact(rfile, size))
            crlf = rfile.readline(4)
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError("missing chunk CRLF")
    cl_raw = headers.get("Content-Length")
    if cl_raw is None or not str(cl_raw).strip():
        return b""
    try:
        n = int(str(cl_raw).strip())
    except ValueError as ex:
        raise ValueError("invalid Content-Length") from ex
    if n < 0:
        raise ValueError("negative Content-Length")
    if n > max_bytes:
        raise OverflowError("request body exceeds limit")
    return _read_exact(rfile, n) if n > 0 else b""


def _client_disconnected(sock):
    """Non-blocking check whether a client TCP socket has already received FIN/RST."""
    if _hr is not None:
        return _hr.client_disconnected(sock, select_mod=select)
    if sock is None:
        return True
    try:
        if sock.fileno() < 0:
            return True
        if hasattr(select, "poll"):
            p = select.poll()
            p.register(sock, select.POLLIN | select.POLLPRI)
            ev = p.poll(0)
            if not ev:
                return False
            mask = ev[0][1]
            if mask & (select.POLLERR | select.POLLNVAL):
                return True
            if (mask & select.POLLHUP) and not (mask & (select.POLLIN | select.POLLPRI)):
                return True
            peek = sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))
            if not peek:
                return True
            return bool(mask & select.POLLHUP)
        r, _, err = select.select([sock], [], [sock], 0)
        if err:
            return True
        if r:
            peek = sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))
            if not peek:
                return True
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True
    return False


def _response_socket(conn, resp):
    """Return the underlying socket for an HTTPResponse (even when Connection: close detached conn.sock)."""
    if _hr is not None:
        return _hr.response_socket(conn, resp)
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    sock = getattr(raw, "_sock", None)
    if sock is not None:
        return sock
    return getattr(conn, "sock", None)


def _response_has_buffered_data(resp, back_sock):
    """True when `resp.fp` already has unread body bytes buffered without blocking on `back_sock`."""
    if _hr is not None:
        return _hr.response_has_buffered_data(resp, back_sock)
    fp = getattr(resp, "fp", None)
    if fp is None or back_sock is None:
        return True
    try:
        old_timeout = back_sock.gettimeout()
    except OSError:
        return True
    try:
        back_sock.setblocking(False)
        try:
            peeked = fp.peek(3)
        except BlockingIOError:
            return False
        if not peeked:
            return False
        if getattr(resp, "chunked", False) and getattr(resp, "chunk_left", None) == 0:
            return len(peeked) > 2
        return True
    except (OSError, ValueError):
        return True
    finally:
        try:
            back_sock.settimeout(old_timeout)
        except OSError:
            pass


def _wait_backend_readable(back_sock, client_sock, deadline, stop_check=None, poll_interval=RELAY_POLL_INTERVAL):
    """Wait until `back_sock` is readable while watching `client_sock` for disconnect.

    Returns one of ``"ready"``, ``"client_gone"``, ``"stopping"``, or ``"timeout"``.
    Uses ``select.poll`` on POSIX (no 1024-fd cap) and ``select.select`` on Windows,
    never triggering ``SocketIO`` timeout poisoning on the backend stream.
    """
    if _hr is not None:
        return _hr.wait_backend_readable_status(
            back_sock,
            client_sock,
            deadline,
            stop_check=stop_check,
            poll_interval=poll_interval,
            select_mod=select,
        )
    watch_client = client_sock is not None
    while True:
        if stop_check is not None and stop_check():
            return "stopping"
        if watch_client and _client_disconnected(client_sock):
            return "client_gone"
        rem = deadline - time.monotonic()
        if rem <= 0:
            return "timeout"
        wait = min(poll_interval, rem)
        if back_sock is None:
            return "ready"
        try:
            if back_sock.fileno() < 0:
                return "ready"
            if hasattr(select, "poll"):
                p = select.poll()
                b_fd = back_sock.fileno()
                p.register(b_fd, select.POLLIN | select.POLLPRI)
                c_fd = None
                if watch_client:
                    try:
                        c_fd = client_sock.fileno()
                        if c_fd >= 0:
                            p.register(c_fd, select.POLLIN | select.POLLPRI)
                        else:
                            return "client_gone"
                    except OSError:
                        return "client_gone"
                events = p.poll(int(max(1, wait * 1000)))
                if not events:
                    continue
                b_ready = False
                c_ready = False
                for fd, _mask in events:
                    if fd == b_fd:
                        b_ready = True
                    elif c_fd is not None and fd == c_fd:
                        c_ready = True
                if c_ready:
                    if _client_disconnected(client_sock):
                        return "client_gone"
                    watch_client = False
                if b_ready:
                    return "ready"
                continue

            rlist = [back_sock]
            xlist = [back_sock]
            if watch_client:
                rlist.append(client_sock)
                xlist.append(client_sock)
            rd, _, xr = select.select(rlist, [], xlist, wait)
            if watch_client and (client_sock in rd or client_sock in xr):
                if _client_disconnected(client_sock):
                    return "client_gone"
                watch_client = False
            if back_sock in rd or back_sock in xr:
                return "ready"
        except InterruptedError:
            continue
        except (OSError, ValueError):
            if watch_client and _client_disconnected(client_sock):
                return "client_gone"
            return "ready"


if _hr is not None:
    _NoDelayHTTPConnection = _hr.NoDelayHTTPConnection
else:
    class _NoDelayHTTPConnection(http.client.HTTPConnection):
        def connect(self):
            super().connect()
            try:
                if self.sock is not None:
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


class Switchboard:
    """Local OpenAI-compatible relay between DeepSeek Harness and `yasakani serve`.

    Always active (both single-model and multi-model):
    - Strips unregistered DeepSeek cloud `web_search` from `tools` (keeping local `web_fetch` intact).
    - Decodes `Transfer-Encoding: chunked` POST bodies cleanly for `yasakani serve`.
    - Answers `GET /v1/models` with every registered model and `GET /health` with 503 during model switches.
    - When multiple models are installed, stops and restarts `yasakani serve` on demand when a request names
      another model, waiting for the backend port to clear before respawning.
    - Enforces loopback Host / Origin / Sec-Fetch-Site checks and clean shutdown with zero orphan servers.
    """

    def __init__(self, ui, dirs, start, front_port, back_port, log_path, remember=None,
                 model_ids=None, model_names=None, max_output_cap=MAX_OUTPUT, thinking_budget_cap=THINKING_BUDGET):
        self.ui, self.dirs, self.start, self.front, self.back = ui, dict(dirs), start, front_port, back_port
        self.log_path, self.remember = log_path, remember
        self.model_ids = dict(model_ids) if model_ids is not None else {m: model_id_for_dir(m, d) for m, d in self.dirs.items()}
        self.model_names = dict(model_names) if model_names is not None else {m: model_short_name(ui, m, d) for m, d in self.dirs.items()}
        self.by_id = {mid: m for m, mid in self.model_ids.items()}
        self.max_output_cap = max_output_cap
        self.thinking_budget_cap = thinking_budget_cap
        self.created = int(time.time())
        self.lock = threading.Lock()                     # one chat request at a time, and no switch in the middle of one
        self.state = threading.Lock()                    # proc, switching and _stopping are synchronized here
        self.stop_event = threading.Event()
        self.proc, self.health, self.model = None, None, None
        self.effective_max_output = None
        self.effective_thinking_budget = 0
        self.switching = False
        self._stopping = False
        self.httpd = None

    def set_model_id(self, model, new_id):
        with self.state:
            self.model_ids[model] = new_id
            self.by_id = {mid: m for m, mid in self.model_ids.items()}

    def all_model_ids(self):
        with self.state:
            return [self.model_ids[m] for m in self.dirs]

    def current_model_id(self):
        with self.state:
            if self.model is None:
                return None
            return self.model_ids.get(self.model, self.model)

    def _update_budget_limits(self, model, health):
        ctx = model_context_window(model, self.dirs.get(model), loaded_health=health)
        mo = calc_max_output(ctx, self.max_output_cap)
        tb = calc_thinking_budget(self.thinking_budget_cap, mo)
        self.effective_max_output = mo
        self.effective_thinking_budget = tb

    def _wait_port_free(self, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._stopping or port_is_free(self.back):
                return True
            time.sleep(0.2)
        return port_is_free(self.back)

    def load(self, model):
        with self.state:
            if self._stopping:
                return False
        proc, health = self.start(self.dirs[model], self.back)
        with self.state:
            if self._stopping:
                self.proc = None
                self.health = None
                stop_now = True
            else:
                self.proc, self.health = proc, health
                stop_now = False
        if stop_now:
            stop_tree(proc)
            return False
        if health is None:
            stop_tree(proc)
            with self.state:
                if self.proc is proc:
                    self.proc = None
            return False
        with self.state:
            self.model = model
            self._update_budget_limits(model, health)
        return True

    def ended(self):
        """The exit code of the model server if it has ended by itself (not while a switch replaces it), else None."""
        with self.state:
            if self.switching or self._stopping or self.proc is None:
                return None
            return self.proc.poll()

    def ensure(self, model):
        """With the lock held: make `model` the loaded one.  False if it could not be loaded (the one before is loaded again)."""
        with self.state:
            if self._stopping:
                return False
            if model == self.model and self.proc is not None and self.proc.poll() is None:
                return True
            old = self.model
            self.switching = True
        t0 = time.time()
        names = dict(
            a=self.model_names.get(old, model_short_name(self.ui, old, self.dirs.get(old))),
            b=self.model_names.get(model, model_short_name(self.ui, model, self.dirs.get(model))),
        )
        try:
            self.ui.say("switching", t=time.strftime("%H:%M:%S"), **names)
            stop_tree(self.proc)
            self._wait_port_free()
            with self.state:
                if self._stopping:
                    return False
            if self.load(model):
                self.ui.say("switched", t=time.strftime("%H:%M:%S"), s=time.time() - t0)
                if self.remember:
                    self.remember(model)
                return True
            with self.state:
                if self._stopping:
                    return False
            self.ui.say("switch_fail", t=time.strftime("%H:%M:%S"), p=self.log_path, **names)
            self._wait_port_free()
            if old and not self._stopping:
                self.load(old)
            return False
        finally:
            with self.state:
                self.switching = False

    def serve(self):
        board = self

        class Relay(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

            def _send_json(self, code, obj, *, close=False, extra_headers=None):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def _plain(self, code, message, kind, *, close=False, extra_headers=None):
                self._send_json(code, {"error": {"message": message, "type": kind}}, close=close, extra_headers=extra_headers)

            def _pass(self, method):
                host = (self.headers.get("Host") or "").lower()
                allowed_hosts = (
                    "127.0.0.1:%d" % board.front,
                    "localhost:%d" % board.front,
                    "[::1]:%d" % board.front,
                )
                sec_fetch = (self.headers.get("Sec-Fetch-Site") or "none").lower()
                if host not in allowed_hosts or self.headers.get("Origin") or sec_fetch not in ("same-origin", "none"):
                    return self._plain(403, "forbidden", "forbidden", close=True)

                req_path = self.path.split("?", 1)[0]
                if method == "GET":
                    if req_path in ("/v1/models", "/v1/models/"):
                        return self._send_json(200, {
                            "object": "list",
                            "data": [
                                {"id": mid, "object": "model", "created": board.created, "owned_by": "yasakani"}
                                for mid in board.all_model_ids()
                            ],
                        }, extra_headers={"Cache-Control": "no-store"})
                    if req_path.startswith("/v1/models/"):
                        mid = req_path[len("/v1/models/"):]
                        with board.state:
                            known = mid in board.by_id
                        if known:
                            return self._send_json(200, {
                                "id": mid, "object": "model", "created": board.created, "owned_by": "yasakani",
                            }, extra_headers={"Cache-Control": "no-store"})
                    if req_path == "/health":
                        with board.state:
                            stopping = board._stopping
                            switching = board.switching
                            cur_id = board.model_ids.get(board.model, board.model) if board.model else None
                        if stopping:
                            return self._send_json(503, {"status": "stopping"}, extra_headers={"Cache-Control": "no-cache"})
                        if switching:
                            return self._send_json(503, {"status": "switching", "model": cur_id},
                                                   extra_headers={"Cache-Control": "no-cache", "Retry-After": "5"})

                try:
                    raw = read_http_body(self.rfile, self.headers) if method == "POST" else b""
                except OverflowError:
                    return self._plain(413, "request body too large", "invalid_request_error", close=True)
                except ValueError as ex:
                    return self._plain(400, str(ex), "invalid_request_error", close=True)

                want = None
                parsed_body = None
                if method == "POST" and raw:
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed, dict):
                            parsed_body = parsed
                            want = board.by_id.get(parsed.get("model"))
                            if strip_unregistered_tools(parsed):
                                raw = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                    except (ValueError, UnicodeDecodeError):
                        pass

                chat = (method == "POST")
                locked = False
                if chat:
                    while not board.lock.acquire(timeout=RELAY_POLL_INTERVAL):
                        with board.state:
                            if board._stopping:
                                try:
                                    return self._plain(503, "the server is stopping", "unavailable", close=True)
                                except OSError:
                                    self.close_connection = True
                                    return
                        if _client_disconnected(self.connection):
                            self.close_connection = True
                            return
                    locked = True
                c = None
                r = None
                try:
                    with board.state:
                        if board._stopping:
                            try:
                                return self._plain(503, "the server is stopping", "unavailable", close=True)
                            except OSError:
                                self.close_connection = True
                                return
                    if _client_disconnected(self.connection):
                        self.close_connection = True
                        return
                    if chat and want and len(board.dirs) > 1 and want != board.model:
                        if not board.ensure(want):
                            try:
                                return self._plain(503, "the model could not be loaded", "unavailable", close=True)
                            except OSError:
                                self.close_connection = True
                                return
                        if _client_disconnected(self.connection):
                            self.close_connection = True
                            return
                    if chat and parsed_body is not None and "thinking_budget" not in parsed_body:
                        with board.state:
                            eff_tb = board.effective_thinking_budget
                            eff_mo = board.effective_max_output
                            srv_tb = int((board.health or {}).get("thinking_budget") or 0)
                        if eff_tb > 0 and eff_mo and srv_tb > eff_mo:
                            parsed_body["thinking_budget"] = eff_tb
                            raw = json.dumps(parsed_body, ensure_ascii=False).encode("utf-8")

                    def _is_stopping():
                        with board.state:
                            return board._stopping

                    # Phase 1: Backend connect / request / response headers (errors here are HTTP 502)
                    try:
                        c = _NoDelayHTTPConnection("127.0.0.1", board.back, timeout=RELAY_BACKEND_TIMEOUT)
                        hdrs = {}
                        if raw:
                            hdrs["Content-Type"] = self.headers.get("Content-Type") or "application/json"
                            hdrs["Content-Length"] = str(len(raw))
                        c.request(method, self.path, raw if raw else None, hdrs)
                        wait_res = _wait_backend_readable(
                            c.sock,
                            self.connection,
                            time.monotonic() + RELAY_BACKEND_TIMEOUT,
                            stop_check=_is_stopping,
                        )
                        if wait_res == "client_gone":
                            self.close_connection = True
                            return
                        if wait_res == "stopping":
                            try:
                                return self._plain(503, "the server is stopping", "unavailable", close=True)
                            except OSError:
                                self.close_connection = True
                                return
                        if wait_res == "timeout":
                            raise TimeoutError("backend response headers timed out")
                        r = c.getresponse()
                    except (OSError, http.client.HTTPException):
                        try:
                            self._plain(502, "the model server did not answer", "unavailable", close=True)
                        except OSError:
                            self.close_connection = True
                        return

                    if _client_disconnected(self.connection):
                        self.close_connection = True
                        return

                    # Phase 2: Forward headers + body to client (write errors here are client disconnects)
                    try:
                        self.send_response(r.status)
                        self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
                        saw_nosniff = False
                        for hname in FORWARDED_RESPONSE_HEADERS:
                            hval = r.getheader(hname)
                            if hval is not None:
                                self.send_header(hname, hval)
                                if hname.lower() == "x-content-type-options":
                                    saw_nosniff = True
                        if not saw_nosniff:
                            self.send_header("X-Content-Type-Options", "nosniff")
                        length = r.getheader("Content-Length")
                        if length is not None:
                            self.send_header("Content-Length", length)
                        else:                                   # a stream: it ends when the connection is closed
                            self.send_header("Connection", "close")
                            self.close_connection = True
                        self.end_headers()
                        back_sock = _response_socket(c, r)
                        while True:
                            if r.fp is None or (not r.chunked and r.length == 0):
                                break
                            if _client_disconnected(self.connection):
                                self.close_connection = True
                                break
                            if back_sock is not None and not _response_has_buffered_data(r, back_sock):
                                wait_res = _wait_backend_readable(
                                    back_sock,
                                    self.connection,
                                    time.monotonic() + RELAY_BACKEND_TIMEOUT,
                                    stop_check=_is_stopping,
                                )
                                if wait_res != "ready":
                                    self.close_connection = True
                                    break
                            try:
                                b = r.read1(65536)
                            except (OSError, http.client.HTTPException):
                                self.close_connection = True
                                break
                            if not b:
                                break
                            self.wfile.write(b)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        self.close_connection = True            # the screen went away (cancelled request): closing `r`/`c` alerts backend
                finally:
                    if r is not None:
                        try:
                            r.close()
                        except OSError:
                            pass
                    if c is not None:
                        try:
                            c.close()
                        except OSError:
                            pass
                    if locked:
                        board.lock.release()

            def do_GET(self):
                self._pass("GET")

            def do_POST(self):
                self._pass("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.front), Relay)
        self.front = self.httpd.server_address[1]
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        with self.state:
            self._stopping = True
            proc = self.proc
        self.stop_event.set()
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        stop_tree(proc)
        # Re-check under state lock in case a concurrent load() just spawned a process before seeing _stopping
        with self.state:
            extra = self.proc
            self.proc = None
        if extra is not None and extra is not proc:
            stop_tree(extra)


def stream_check(port, model_id):
    """A streamed answer through the relay arrives piece by piece, not all at the end.  Returns (name, ok, detail)."""
    c = None
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        c.request("POST", "/v1/chat/completions", json.dumps({
            "model": model_id, "stream": True, "max_tokens": 200, "enable_thinking": False,
            "messages": [{"role": "user", "content": "Count from 1 to 40, one number per line."}]}).encode("utf-8"), {"Content-Type": "application/json"})
        r = c.getresponse()
        t0, times, data = time.time(), [], b""
        while True:
            b = r.read1(65536)
            if not b:
                break
            times.append(time.time() - t0)
            data += b
        n = data.count(b"data: ")
        ok = r.status == 200 and b"[DONE]" in data and len(times) >= 2 and n >= 10
        return ("stream through the relay", ok, "status %s, %d pieces in %d reads, first after %.2f s, last after %.2f s"
                % (r.status, n, len(times), times[0] if times else -1, times[-1] if times else -1))
    except Exception as ex:  # noqa: BLE001
        return ("stream through the relay", False, "%s: %s" % (type(ex).__name__, str(ex)[:120]))
    finally:
        if c is not None:
            try:
                c.close()
            except OSError:
                pass


def has_quickstart(d):
    return os.path.isfile(os.path.join(d, "quickstart_state.json")) and os.path.isfile(os.path.join(d, "venv", "Scripts", "python.exe"))


def find_quickstart(base):
    """The folder where START.cmd of the quickstart put the engine: the folder of START_HARNESS.cmd, the folder above it, or a
    folder inside or next to it.  When there are several, the one whose quickstart was used last.  None if there is none."""
    up = os.path.dirname(base)
    cands = [base, up]
    for d in (base, up):
        try:
            cands += [os.path.join(d, name) for name in sorted(os.listdir(d))]
        except OSError:
            pass
    seen, found = set(), []
    for d in cands:
        k = os.path.normcase(os.path.abspath(d))
        if k in seen:
            continue
        seen.add(k)
        try:
            if os.path.isdir(d) and has_quickstart(d):
                found.append(d)
        except OSError:
            pass
    if not found:
        return None
    if has_quickstart(base):
        return base

    def used(d):
        try:
            return os.path.getmtime(os.path.join(d, "quickstart_state.json"))
        except OSError:
            return 0.0
    return max(found, key=used)


def selftest(engine_port, web_url, model_id, budget=None):
    """The server answers with a tool call, and the web screen answers.  Returns a list of (name, ok, detail)."""
    out = []
    st, h = get_json(engine_port, "/health")
    out.append(("server /health", st == 200 and (h or {}).get("status") == "ok", json.dumps(h)[:160]))
    if budget is not None:
        out.append(("server thinking budget", (h or {}).get("thinking_budget") == budget, "%s (asked for %s)" % ((h or {}).get("thinking_budget"), budget)))
    body = json.dumps({
        "model": model_id, "stream": False, "max_tokens": 200, "temperature": 0, "enable_thinking": False,
        "messages": [{"role": "user", "content": "What is the weather in Kyoto? Use the tool."}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    }).encode("utf-8")
    c = None
    try:
        c = http.client.HTTPConnection("127.0.0.1", engine_port, timeout=300)
        t0 = time.time()
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        d = json.loads(r.read().decode("utf-8"))
        ch = (d.get("choices") or [{}])[0]
        calls = (ch.get("message") or {}).get("tool_calls") or []
        name = ((calls[0].get("function") or {}).get("name")) if calls else None
        args = ((calls[0].get("function") or {}).get("arguments")) if calls else None
        ok = r.status == 200 and ch.get("finish_reason") == "tool_calls" and name == "get_weather" and "kyoto" in str(args).lower()
        out.append(("server tool call", ok, "status %s, finish %s, call %s %s, %.2f s" % (r.status, ch.get("finish_reason"), name, str(args)[:60], time.time() - t0)))
    except Exception as ex:  # noqa: BLE001
        out.append(("server tool call", False, "%s: %s" % (type(ex).__name__, str(ex)[:120])))
    finally:
        if c is not None:
            try:
                c.close()
            except OSError:
                pass
    m = re.match(r"http://127\.0\.0\.1:(\d+)(/.*)?$", web_url or "")
    if not m:
        out.append(("web screen", False, "no address"))
    else:
        c2 = None
        try:
            # the address with the token is answered with the page or with a redirect to it: either says the screen is up
            c2 = http.client.HTTPConnection("127.0.0.1", int(m.group(1)), timeout=30)
            c2.request("GET", m.group(2) or "/")
            r = c2.getresponse()
            r.read()
            out.append(("web screen answers", r.status in (200, 301, 302, 303, 307, 308), "status %s" % r.status))
        except Exception as ex:  # noqa: BLE001
            out.append(("web screen answers", False, "%s: %s" % (type(ex).__name__, str(ex)[:120])))
        finally:
            if c2 is not None:
                try:
                    c2.close()
                except OSError:
                    pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="YASAKANI harness starter")
    ap.add_argument("--home", help="the quickstart folder (default: looked for near START_HARNESS.cmd)")
    ap.add_argument("--model",
                    help="which installed model to start with (quality|speed|max|light|inkling2|gemma4|qwen4 or a Qwen4 folder name)")
    ap.add_argument("--workspace", help="work folder shown in the agent screen (default on Windows: ~/yasakani_workspace when ASCII)")
    ap.add_argument("--lang", choices=("ja", "en"))
    ap.add_argument("--thinking", choices=("off", "low", "medium", "high"), default=THINKING,
                    help="how much a new session thinks before it answers (default: %(default)s; the screen can change it)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window; print the address only")
    ap.add_argument("--yes", action="store_true", help="answer yes to questions")
    ap.add_argument("--loop", type=int, choices=tuple(range(1, LOOP_MAX + 1)), metavar="1..3", default=None,
                    help="LOOPthinking mode passes (1..3) for Qwen3.8-27B / Qwen4-35B-A3B")
    ap.add_argument(
        "--loop-adapter",
        help="path to the LOOPthinking adapter file for Qwen3.8-27B (ckpt_200.safetensors) or Qwen4-35B-A3B (ckpt_best.safetensors) "
             "(default: <model-dir>/loop_adapter or ~/.cache/yasakani/loop_adapters/{v3.1,qwen4_v2.2})",
    )
    ap.add_argument("--engine-port", type=int, default=8765)
    ap.add_argument("--web-port", type=int, default=3180)        # not 3080, the usual port of a DeepSeek Harness the user may run himself:
                                                                 # a browser keeps the settings of a page per address, and the two would share them
    for k in ("dsh-dir", "pypath", "model-dir", "dll", "python", "node", "stop-file", "npm-cache", "node-url", "harness-dir"):
        ap.add_argument("--" + k, help=argparse.SUPPRESS)
    ap.add_argument("--models", help=argparse.SUPPRESS)                      # for tests: quality=DIR,speed=DIR instead of home/models
    ap.add_argument("--max-output", type=int, default=MAX_OUTPUT, help=argparse.SUPPRESS)
    ap.add_argument("--thinking-budget", type=int, default=THINKING_BUDGET, help=argparse.SUPPRESS)       # 0 = no limit
    ap.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--minutes", type=float, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--any-os", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--own-node", action="store_true", help=argparse.SUPPRESS)      # behave as if the PC had no Node.js
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ui = Ui(a.lang or ui_language())
    print()
    ui.say("banner", v=HARNESS_VERSION)
    print(REPO_URL)
    print()
    ui.say("what", src=DSH_SOURCE)
    if sys.platform != "win32" and not a.any_os:
        ui.say("not_windows")
        return 2

    here = os.path.dirname(os.path.abspath(__file__))
    base = os.path.dirname(here) if os.path.basename(here).lower() == "harness_files" else here     # the folder of START_HARNESS.cmd
    home = os.path.abspath(a.home) if a.home else (find_quickstart(base) or base)
    try:
        home.encode("ascii")
    except UnicodeEncodeError:
        ui.say("bad_path", p=home)
        return 2
    n = 3

    # 1. what the quickstart installed, Node.js, DeepSeek Harness
    ui.step(1, n, "s_setup")
    st = {}
    try:
        with open(os.path.join(home, "quickstart_state.json"), encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        pass
    vpy = a.python or os.path.join(home, "venv", "Scripts", "python.exe")
    dirs = discover_model_dirs(home, a.models)
    ordered_keys = [m for m in MODEL_ORDER if m in dirs] + [m for m in sorted(dirs) if m not in MODEL_ORDER]

    if a.model and not a.model_dir:
        if a.model not in dirs and a.model == "qwen4":
            q4_keys = [k for k in ordered_keys if is_qwen4_dir(dirs[k])]
            if q4_keys:
                a.model = q4_keys[0]
        if a.model not in dirs and a.model not in MODEL_ORDER:
            ui.say("bad_model", m=a.model)
            return 2

    hdir = os.path.abspath(a.harness_dir) if a.harness_dir else os.path.join(base, "harness")
    try:
        hdir.encode("ascii")
    except UnicodeEncodeError:
        ui.say("bad_path", p=hdir)
        return 2
    hstate_path = os.path.join(hdir, "harness_state.json")           # the model used last, when two or more are installed
    try:
        with open(hstate_path, encoding="utf-8") as f:
            hstate = json.load(f)
    except (OSError, ValueError):
        hstate = {}

    multi = len(dirs) >= 2 and not a.model_dir          # two or more installed: the screen lists them all and can switch
    if a.model_dir:
        mdir = os.path.abspath(a.model_dir)
        model = a.model or detect_model_family(mdir)
    else:
        model = a.model
        if not model:
            model = next((m for m in [hstate.get("model"), st.get("model")] + ordered_keys if m in dirs), None)
        model = model or st.get("model") or (ordered_keys[0] if ordered_keys else "quality")
        mdir = dirs.get(model, os.path.join(home, "models", model))

    dll = find_engine_dll(home, a.dll, for_qwen4=is_qwen4_dir(mdir))
    if not (os.path.isfile(vpy) and os.path.isfile(dll) and is_model_dir(mdir)):
        ui.say("no_setup", p=home if a.home else base)
        return 2
    ui.say("home_is", p=home)

    if is_server_busy(a.engine_port, timeout=2):
        ui.say("busy", n=a.engine_port)                 # two models do not fit into the memory of one GPU
        return 2

    env = dict(os.environ)
    env["YASAKANI_DLL"] = dll
    env["YASAKANI_MODEL_DIR"] = mdir
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if a.pypath:
        env["PYTHONPATH"] = a.pypath
    else:
        env.pop("PYTHONPATH", None)
    try:
        probe = subprocess.run([vpy, "-X", "utf8", "-c", "import yasakani, yasakani.textio as t; print(yasakani.__version__, hasattr(t, 'ToolCallFilter'))"],
                               env=env, capture_output=True, text=True, timeout=120)
        ver, has_tools = (probe.stdout.split() + ["?", "False"])[:2]
    except (OSError, subprocess.SubprocessError):
        ver, has_tools = "?", "False"
    print("yasakani %s" % ver)
    if has_tools != "True":
        ui.say("no_tools")
        return 2
    ui.say("model_is", m=os.path.basename(mdir.rstrip("\\/")) + "  (" + mdir + ")")
    if multi:
        ui.say("two_models", n=len(dirs), m=model_short_name(ui, model, mdir))

    # Node.js: the one named for a test, else one of NODE_MIN or newer on this PC, else the one kept inside the harness folder
    node = os.path.abspath(a.node) if a.node else shutil.which("node")
    nv = node_version(node) if node else None
    if not a.node and (not nv or nv[0] < NODE_MIN or a.own_node):
        node = own_node(hdir)
        if not node:
            node = fetch_node(ui, hdir, a.yes, a.node_url)
            if not node:
                return 2
        nv = node_version(node)
        if not nv:
            ui.say("node_fail", e="node.exe does not start", n=NODE_MIN)
            return 2
        ui.say("node_own")
    elif not nv:
        ui.say("node_fail", e="node does not start", n=NODE_MIN)
        return 2
    ui.say("node_is", v=nv[1])
    dsh_dir = os.path.abspath(a.dsh_dir) if a.dsh_dir else os.path.join(hdir, "dsh")
    pkg = os.path.join(dsh_dir, "node_modules", "@deepseek-ai", "dsh")
    bin_js = os.path.join(pkg, "lib", "bin.js")
    if not os.path.isfile(bin_js):
        ui.say("no_dsh", p=dsh_dir)
        os.makedirs(os.path.join(hdir, "logs"), exist_ok=True)
        if a.dsh_dir or not install_dsh(ui, here, hdir, dsh_dir, node, a.yes, os.path.join(hdir, "logs", "install.txt"), a.npm_cache):
            return 2
        if not os.path.isfile(bin_js):
            ui.say("dsh_fail", c=0, p=os.path.join(hdir, "logs", "install.txt"))
            return 2
    try:
        with open(os.path.join(pkg, "package.json"), encoding="utf-8") as f:
            dsh_ver = json.load(f).get("version") or "?"
    except (OSError, ValueError):
        dsh_ver = "?"
    ui.say("dsh_is", v=dsh_ver)
    if dsh_ver != DSH_VERSION:
        ui.say("dsh_other", t=DSH_VERSION)

    workspace_dir = default_workspace_dir(hdir, explicit_workspace=a.workspace, harness_dir_explicit=bool(a.harness_dir))
    try:
        workspace_dir.encode("ascii")
    except UnicodeEncodeError:
        ui.say("bad_path", p=workspace_dir)
        return 2

    for d in ("home", "tmp", "workspace", "logs"):
        os.makedirs(os.path.join(hdir, d), exist_ok=True)
    os.makedirs(workspace_dir, exist_ok=True)
    if migrate_workspace_storage(os.path.join(hdir, "home"), os.path.join(hdir, "workspace"), workspace_dir):
        ui.say("ws_migrated", p=workspace_dir)

    # found by the screen from its home folder harness/home/profiles/web: node looks in the node_modules of the folders above
    has_ja = copy_plugin(os.path.join(here, "plugins", "yasakani-dsh-ja"), os.path.join(hdir, "node_modules", "yasakani-dsh-ja"))
    log = lambda name: os.path.join(hdir, "logs", name)                     # noqa: E731

    engine_port = pick_port(a.engine_port)
    back_port = pick_port(engine_port + 1)
    web_port = pick_port(a.web_port, avoid=(engine_port, back_port))

    def remember(m):
        try:
            with open(hstate_path, "w", encoding="utf-8") as f:
                json.dump({"model": m}, f)
        except OSError:
            pass

    loop_passes = int(a.loop) if a.loop is not None else int(st.get("loop_passes") or 1)
    loop_adapter = find_loop_adapter(a.loop_adapter, home, mdir)
    is_q4_initial = (detect_model_family(mdir, hint=model) == "qwen4")
    expected_loop_file = LOOP_FILE_QWEN4 if is_q4_initial else LOOP_FILE
    expected_loop_cache = "~/.cache/yasakani/loop_adapters/qwen4_v2.2/" if is_q4_initial else "~/.cache/yasakani/loop_adapters/v3.1/"
    if a.loop and a.loop > 1:
        if not multi and not is_loop_capable_dir(mdir, hint=model):
            ui.say("loop_unsupported", p=a.loop, m=model_short_name(ui, model, mdir))
        elif is_loop_capable_dir(mdir, hint=model) and not loop_adapter:
            ui.say("loop_no_adapter", p=a.loop, f=expected_loop_file, c=expected_loop_cache)
    elif loop_passes > 1 and not loop_adapter and is_loop_capable_dir(mdir, hint=model):
        ui.say("loop_no_adapter", p=loop_passes, f=expected_loop_file, c=expected_loop_cache)

    active_dirs = {m: dirs[m] for m in ordered_keys} if multi else {model: mdir}
    active_model_ids = {}
    used_ids = set()
    for mk, mfld in active_dirs.items():
        mid = model_id_for_dir(mk, mfld)
        if mid in used_ids:
            mid = "%s-%s" % (mid, mk)
        used_ids.add(mid)
        active_model_ids[mk] = mid
    active_model_names = {mk: model_short_name(ui, mk, mfld) for mk, mfld in active_dirs.items()}

    dsh = board = None
    dsh_log = None
    pump_thread = None
    code = 0
    try:
        # 2. the model (always routed through Switchboard so web_search is stripped and chunked POSTs work)
        ui.step(2, n, "s_server")
        t0 = time.time()

        def _start_for_dir(d, port):
            m_key = next((k for k, v in active_dirs.items() if v == d), model)
            m_dll = find_engine_dll(home, a.dll, for_qwen4=is_qwen4_dir(d))
            m_ctx = model_context_window(m_key, d)
            m_out = calc_max_output(m_ctx, a.max_output)
            m_tb = calc_thinking_budget(a.thinking_budget, m_out)
            m_env = dict(env)
            m_env["YASAKANI_THINKING_BUDGET"] = str(m_tb)
            adp = find_loop_adapter(a.loop_adapter, home, d)
            lp = loop_passes if (loop_passes > 1 and is_loop_capable_dir(d, hint=m_key) and adp) else 1
            return start_server(
                vpy, m_env, d, m_dll, port, log("server.txt"),
                loop_passes=lp, loop_adapter=adp,
                stop_event=board.stop_event if board is not None else None,
            )

        board = Switchboard(
            ui, active_dirs, _start_for_dir,
            engine_port, back_port, log("server.txt"),
            remember=remember if multi else None,
            model_ids=active_model_ids,
            model_names=active_model_names,
            max_output_cap=a.max_output,
            thinking_budget_cap=a.thinking_budget,
        )
        if not board.load(model):
            ui.say("server_fail", p=log("server.txt"))
            return 3
        health = board.health
        if not multi:
            srv_mid = (health or {}).get("model")
            if isinstance(srv_mid, str) and srv_mid.strip():
                active_model_ids[model] = srv_mid.strip()
                board.set_model_id(model, srv_mid.strip())
        board.serve()
        if multi:
            remember(model)
        ui.say("server_ok", s=time.time() - t0)

        model_id = active_model_ids[model]
        context = model_context_window(model, mdir, loaded_health=health)
        max_output = calc_max_output(context, a.max_output)
        eff_budget = calc_thinking_budget(a.thinking_budget, max_output)
        srv_budget = int((health or {}).get("thinking_budget") or 0)
        budget = min(srv_budget, eff_budget) if (srv_budget > 0 and eff_budget > 0) else (srv_budget or eff_budget)

        # 3. the screen
        ui.step(3, n, "s_dsh")

        listed = []
        for mk, mfld in active_dirs.items():
            ctx_m = context if mk == model else model_context_window(mk, mfld)
            mo_m = calc_max_output(ctx_m, a.max_output)
            listed.append((active_model_ids[mk], model_label(ui, mk, mfld), mfld, ctx_m, mo_m))

        patch = os.path.join(hdir, "yasakani.patch.yml")
        with open(patch, "w", encoding="utf-8", newline="\n") as f:
            f.write(PATCH.format(
                engine_port=engine_port,
                model_id=yaml_safe_scalar(model_id),
                models="".join(
                    MODEL_ENTRY.format(
                        id=yaml_safe_scalar(i),
                        name=name.replace("'", "''"),
                        context=ctx_m,
                        max_output=mo_m,
                        inputs=model_inputs(fld),
                    )
                    for i, name, fld, ctx_m, mo_m in listed
                ),
                # without the two lines, thinking is off (the default of the harness): "reasoningEffort" is for the
                # first session, "reasoning" is the level a model has when it is picked on the screen
                reasoning="" if a.thinking == "off" else "        reasoning: %s\n" % a.thinking,
                effort="" if a.thinking == "off" else "    reasoningEffort: %s\n" % a.thinking,
                documents=workspace_dir.replace("'", "''"),
            ))
            compaction_yaml = build_compaction_patch(listed, dsh_dir=dsh_dir)
            if compaction_yaml:
                f.write(compaction_yaml)
            if has_ja:
                f.write(PATCH_JA)

        denv = dict(os.environ)
        node_dir = os.path.dirname(os.path.abspath(node))
        denv["PATH"] = node_dir + (os.pathsep + denv["PATH"] if denv.get("PATH") else "")
        denv["DSH_HOME"] = os.path.join(hdir, "home")
        denv["DSH_TELEMETRY_DISABLED"] = "1"
        denv["YASAKANI_API_KEY"] = "local"                                  # the local server asks for no key; the harness wants a value
        denv["TEMP"] = denv["TMP"] = os.path.join(hdir, "tmp")              # the harness leaves small folders behind at every start: keep them here
        for _k in ("DSH_TELEMETRY_OTLP_URL", "DSH_PRODUCT_ANALYTICS_OTLP_URL",
                   "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_SEARCH_BASE_URL"):
            denv.pop(_k, None)
        cmd = [node, bin_js, "--profile", "web", "--patch", patch, "--port", str(web_port)]
        if a.no_browser or a.selftest:
            cmd.append("--no-open")
        dsh_log = open(log("screen.txt"), "ab")
        dsh_log.write(("\n==== %s  port %d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), web_port)).encode())
        dsh_log.flush()
        dsh = subprocess.Popen(cmd, cwd=workspace_dir, env=denv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL)
        found = {}

        def pump():
            try:
                for raw in iter(dsh.stdout.readline, b""):
                    dsh_log.write(raw)
                    dsh_log.flush()
                    m = re.search(rb"dsh web:\s*(http://\S+)", raw)
                    if m and "url" not in found:
                        found["url"] = m.group(1).decode("ascii", "replace")
            except (OSError, ValueError):
                pass
        pump_thread = threading.Thread(target=pump, daemon=True)
        pump_thread.start()
        t0 = time.time()
        while "url" not in found and time.time() - t0 < 180:
            if dsh.poll() is not None:
                ui.say("screen_fail", p=log("screen.txt"))
                return 4
            time.sleep(0.2)
        if "url" not in found:
            ui.say("screen_fail", p=log("screen.txt"))
            return 4
        print()
        ui.say("open_manual" if (a.no_browser or a.selftest) else "open")
        print("  " + found["url"])
        print()
        ui.say("notes", th=a.thinking)
        ui.say("limit", mo=max_output)
        if budget > 0:
            ui.say("budget", tb=budget)
        print()
        ui.say("support", u=SUPPORT_URL)
        print()
        ui.say("stop_how")

        if a.selftest:
            print()
            ui.say("selftest")
            startup_budget = calc_thinking_budget(a.thinking_budget, calc_max_output(model_context_window(model, mdir), a.max_output))
            res = selftest(engine_port, found["url"], model_id, startup_budget)
            if multi:                                   # to the other model and back, the way the screen asks for it
                for target in ([m for m in active_dirs if m != model][0], model):
                    t1 = time.time()
                    status, _ = post_json(engine_port, "/v1/chat/completions", {
                        "model": active_model_ids[target], "max_tokens": 8, "enable_thinking": False, "messages": [{"role": "user", "content": "hi"}]})
                    res.append(("switch to the %s model" % target, status == 200 and board.model == target,
                                "status %s, loaded %s, %.1f s" % (status, board.model, time.time() - t1)))
                res.append(stream_check(engine_port, model_id))
            for name, ok, detail in res:
                print("  %s  %s  %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)
            code = 0 if all(ok for _, ok, _ in res) else 5
            print("SELFTEST: %s" % ("ALL PASS" if code == 0 else "FAILED"), flush=True)
            if not a.minutes and not a.stop_file:
                return code

        end = time.time() + a.minutes * 60 if a.minutes else None
        beat = 0
        while True:
            rc = board.ended()
            if rc is not None:
                ui.say("ended", w="yasakani serve", c=rc, p=log("server.txt"))
                code = code or 3
                break
            if dsh.poll() is not None:
                ui.say("ended", w="DeepSeek Harness", c=dsh.returncode, p=log("screen.txt"))
                code = code or 4
                break
            if a.stop_file and os.path.exists(a.stop_file):
                break
            if end and time.time() > end:
                break
            time.sleep(0.5)
            beat += 1
            if (a.stop_file or end) and beat % 60 == 0:
                print(time.strftime("[%H:%M:%S]"), "running", flush=True)
        return code
    except KeyboardInterrupt:
        return code
    finally:
        print()
        ui.say("stopping")
        stop_tree(dsh, graceful=True, graceful_timeout=3.0)
        if dsh is not None and dsh.stdout is not None:
            try:
                dsh.stdout.close()
            except OSError:
                pass
        if pump_thread is not None:
            pump_thread.join(timeout=3.0)
        if dsh_log is not None:
            try:
                dsh_log.close()
            except OSError:
                pass
        if board is not None:
            board.stop()
        ui.say("stopped")


if __name__ == "__main__":
    sys.exit(main())
