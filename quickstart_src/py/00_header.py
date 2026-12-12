# -*- coding: utf-8 -*-
"""YASAKANI quickstart (Windows + one NVIDIA RTX GPU of the RTX 30, 40 or 50 series with 12 GB or more; tested on the RTX 5090).

Double-click START.cmd.  This script then
  1. checks this computer (Windows, Python, GPU, NVIDIA driver, free disk space) before anything is downloaded,
  2. lets you pick one of the five models: the four Qwen3.8-27B models and, since 0.3.2, Inkling-2 Mini (experimental; text, and
     images since 0.3.5) (on a 16 GB card the fastest and lightweight models fit; on a 12 GB card the lightweight model fits),
  3. downloads the engine zip from the release page and checks its SHA-256,
  4. makes a private Python environment in this folder and installs the package,
  5. downloads the model folder from Hugging Face,
  6. runs `yasakani info`, `yasakani verify` and `yasakani selfcheck`,
  7. and offers: open the page in your browser (chat, speed test, API address, model switch), measure the speed, compare
     look-ahead on and off, chat in the terminal, or start the local server.

From the second run on (the chosen model passed the checks of step 6 in an earlier run) step 7 opens the browser page directly,
without the model question and the menu.  START.cmd --menu shows the menu again.

The browser page (chat.html) is served by this script on 127.0.0.1 only.  It opens as soon as `yasakani serve` is started and shows
the progress while the model loads (GET /webchat/status).  The script passes the requests of that page on to `yasakani serve`, which
runs on this computer too.  Nothing is sent anywhere else.  The quit button and the model switch of the page are POSTs to this
script (/webchat/shutdown, /webchat/switch_model) that need this address in Host and Origin and a one-time token; the script then
stops `yasakani serve` and ends, or starts it again with the other downloaded model on the same address.

Updates: at every start (at most once an hour), when the menu is shown or the browser page is opened directly, the script asks
GitHub's API for the latest release (one HTTPS request without anything about this computer; it says so first, and
--no-update-check or YASAKANI_NO_UPDATE_CHECK=1 turns it off).
The page's "check for updates" asks the same once, at once, only when it is pressed (also with --no-update-check).
Nothing is updated without a yes (at the menu: the question; in the page: the update button).  An update downloads the start files
of that release, checks them against its SHA256SUMS.txt, keeps the current ones in backup/<version>/, puts the new ones in place and
runs the new quickstart.py, which installs its own engine as usual.  --action rollback goes back.

Everything is kept inside the folder this file is in.  Nothing is installed system-wide.
Run it again any time: finished steps are skipped.

Apache License 2.0 - part of https://github.com/yasakani-dev/yasakani
"""
import argparse
import hashlib
import hmac
import http.client
import inspect
import io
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
import urllib.error
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass
from pathlib import Path
import types
from typing import Any, Dict, Optional, Protocol

QS_VERSION = "0.7.4"
ENGINE_ZIP = "yasakani-0.7.4-win-x64.zip"
ENGINE_URL = "https://github.com/yasakani-dev/yasakani/releases/download/v0.7.4/" + ENGINE_ZIP
ENGINE_SHA256 = "3e739dc48d6bff937bef4e18357945208c3782663e845f5ca93d5ce03d5fb1d7"
# Does the engine zip of ENGINE_SHA256 read images (the image part of Inkling-2 Mini: capability CAP_VISION of its library)?  The
# zips of 0.3.5 and later do; the 0.3.4 zip did not.  The launcher always installs that zip, so this is what yasakani/inkling2.py
# library_has_vision() answers for the server it starts; the context note counts the image part only when it is True.  It changes
# together with ENGINE_ZIP / ENGINE_SHA256 and must be True while INK2_IMAGE is on.
ENGINE_IMAGE = True
# The extras of the package that step 4 installs from the engine folder (python/pyproject.toml: "vision" = Pillow, which image input
# needs).  When pip cannot install them, step 4 installs the package without them, as 0.3.4 did (text only).
ENGINE_EXTRAS = "vision"
PILLOW_REQ = "Pillow>=10"               # the requirement of that extra: added alone later (add_pillow())
PILLOW_CHECK = "from PIL import Image, ImageOps"        # what the package imports for an image (pillow_ok())
REPO_URL = "https://github.com/yasakani-dev/yasakani"
SUPPORT_URL = "https://camp-fire.jp/projects/992233/view"
ENGINE_PORT, WEB_PORT = 8765, 8766      # `yasakani serve` and the browser chat; the next free ports are used if these are taken
LOOP_MAX = 3
QWEN4_LOOP_ADAPTER_VRAM_MIB = 22.8
QWEN4_LOOP_SCRATCH_VRAM_MIB = 32.3
QWEN4_LOOP_FIXED_PER_PASS_MIB = 29.3
QWEN4_LOOP_VERIFY_PER_PASS_MIB = 6.1
QWEN4_LOOP_ROTG4_EXTRA_B_PER_TOK = 2308
QWEN4_LOOP_BF16_EXTRA_B_PER_TOK = 8324

# ---- Integrated DeepSeek Harness (zero-telemetry local agent workspace)
HARNESS_VERSION = "0.7.4"
HARNESS_ZIP = "yasakani-harness-%s.zip" % HARNESS_VERSION
HARNESS_URL = "https://github.com/yasakani-dev/yasakani/releases/download/v%s/%s" % (QS_VERSION, HARNESS_ZIP)
HARNESS_SHA256 = "ac5c8977b1d2a82100ac7a67cce62b822f9640b2badcd6ef6ef2c4a7ae3ef164"
DSH_VERSION = "0.2.1-rc.2"
DSH_NODE_MIN = 24
DSH_NODE_VERSION = "v24.16.0"
DSH_NODE_ZIP = "node-%s-win-x64.zip" % DSH_NODE_VERSION
DSH_NODE_URL = "https://nodejs.org/dist/%s/%s" % (DSH_NODE_VERSION, DSH_NODE_ZIP)
DSH_NODE_SHA256 = "edaca9bd58ec8e92037dac4e877d52f6b8f430b81c18b57e264b4e2fb111cd56"
DSH_PORT = 3180
DSH_MAX_OUTPUT = 98304
DSH_COMPACT_HEADROOM = 65536
DSH_DISABLED_PLUGINS = (
    "otel", "session-telemetry-otel", "desktop-product-telemetry", "product-analytics",
    "message-feedback", "ui-message-feedback", "command-feedback",
    "session-log-deepseek", "ui-settings-session-log", "plugin-package-inventory-deepseek",
    "ui-settings-account", "account-controller", "deepseek-account",
    "llm-deepseek", "llm-deepseek-account",
    "web-search-deepseek", "web-deepseek-api", "ui-settings-web-search",
    "ui-plugin-manager", "plugin-manager",
)
DSH_SCRUB_ENV = (
    "DSH_TELEMETRY_OTLP_URL", "DSH_PRODUCT_ANALYTICS_OTLP_URL",
    "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_SEARCH_BASE_URL",
)

# ---- updates.  The check is one GET of the API below (5 s, no identifiers); the files come only from this repository's release
# download URLs; the start files are the members of the quickstart zip (release.py: LICENSE + quickstart/*).
UPDATE_API = "https://api.github.com/repos/yasakani-dev/yasakani/releases/latest"
UPDATE_DOWNLOAD = REPO_URL + "/releases/download/"
UPDATE_UA = "yasakani-quickstart"
START_FILES = ("LICENSE", "README.txt", "START.cmd", "chat.html", "lookahead_check.py", "quickstart.py")
MAX_START_FILE, MAX_START_ZIP, MAX_SUMS, MAX_API = 4 << 20, 16 << 20, 64 << 10, 1 << 20
CHECK_EVERY = 3600                  # the automatic check: at every start, at most once an hour (until 0.3.4: once a day)
CHECK_NOW_WAIT = 12.0               # the page's "check for updates": how long its request waits for the check (fetch_latest: 5 s)
UPDATE_RC = 75                      # run_web: the page asked for the update; the server is stopped
SWITCH_RC = 76                      # run_web: the page picked another downloaded model (a.web_switch); the server is stopped
QUIT_RC = 77                        # run_web: the quit button of the page; the server is stopped and the launcher ends
CONTROL_MAX_BODY = 4096             # the body of a control request of the page (/webchat/shutdown, /webchat/switch_model)
DEFAULT_MODEL_ID = "qwen3.8-27b"    # the model's id in `yasakani serve` (MODELS[...]["model_id"] for another); once it is ready the
                                    # page gets the engine's own answer
MODEL_ID_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")    # the engine's id goes to the page only when it is a plain name
GPU_CACHE_SECONDS, GPU_QUERY_TIMEOUT = 2.0, 5        # the GPU line of the page: nvidia-smi at most this often, and its time limit
GPU_SETTLE_SECONDS, GPU_SETTLE_MIB = 15.0, 1024      # a model switch waits this long for the GPU memory to come back this near
FAIL_GRACE = 5.0                    # seconds the page's server waits for a page to ask after `yasakani serve` ended by itself
END_GRACE = 2.0                     # seconds the page's server stays after Enter or the end of the server, so the page can say so
REOPEN_SECONDS = 10.0               # a model switch: how long the page's port is tried again
PAGE_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'")

TEST_MODEL_SRC = "YASAKANI_QS_TEST_MODEL_SRC_"      # + the model's name in capitals: tests only, a folder instead of the download
ACTIONS = ("auto", "menu", "bench", "compare", "web", "chat", "serve", "none", "update", "rollback")
MENU = {"1": "web", "2": "bench", "3": "compare", "4": "chat", "5": "serve", "7": "update"}   # "6" and anything else: quit
MENU_DEFAULT = "1"                  # Enter alone opens the page in the browser

GPU_FIELDS = ("index", "uuid", "name", "compute_cap", "memory.total", "memory.used", "driver_version")
INK2_FAST_ENV = "YASAKANI_INK2_FAST"
INK2_VISION_ENV = "YASAKANI_INK2_VISION"

def _load_embedded_module(mod_name, source_text):
    """Load a pure-stdlib embedded fallback module when `yasakani` is not yet installed."""
    mod = types.ModuleType(mod_name)
    sys.modules[mod_name] = mod
    exec(compile(source_text, mod_name, "exec"), mod.__dict__)
    return mod
