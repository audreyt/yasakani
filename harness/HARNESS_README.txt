YASAKANI harness 0.7.4
======================

日本語
------
このパソコンのモデルが動かす「エージェントの画面」を、ブラウザーで開くための起動ファイルです。
モデルが、作業フォルダーのファイルを読み書きしたり、コマンドを実行したりしながら、頼まれた作業を進めます。
（クイックスタートのブラウザー画面「エージェント」タブからも直接起動できます。）

画面は DeepSeek Harness（DeepSeek 社が MIT ライセンスで公開しているソフト。https://github.com/deepseek-ai/deepseek-harness）
を、書きかえずにそのまま使っています。YASAKANI が足しているのは、設定ファイル、ローカル中継サーバー、日本語の表示だけです。
YASAKANI は DeepSeek 社とは関係のない個人の開発で、この組み合わせは公式の物ではありません。

使い方
  1. 先に、クイックスタート（yasakani-quickstart-0.7.4.zip の START.cmd）を最後まで済ませます。
  2. この zip を、クイックスタートのフォルダーの中か、その隣に展開します（英数字だけの場所）。
  3. START_HARNESS.cmd をダブルクリックします。ブラウザーに画面が開きます。
     （作業フォルダーを指定する時は `--workspace フォルダー`、モデルを選ぶ時は `--model 名前` を付けられます。）
  4. 終わる時は、黒い窓で Ctrl+C を押します。

START_HARNESS.cmd がすること
  - クイックスタートが入れたエンジン（yskn.dll / yskn_qwen4.dll）、Python 環境（venv）、モデルのフォルダーを探す
    （クイックスタートの中身は書きかえません）
  - Node.js 24 以上が無ければ、nodejs.org から取ってきて、このフォルダーの中だけに置く（約 37 MB。SHA-256 を確認します）
  - 初めての起動の時、DeepSeek Harness 0.2.1-rc.2 を npm から入れる（約 600 個のパッケージ、約 730 MB。
    固定したロックファイルの版とチェックサムの通りに入れます）
  - クイックスタートの yasakani パッケージでモデルのサーバーを起動し、ローカル中継サーバー経由で接続する
  - DeepSeek Harness を起動して、ブラウザーで画面を開く

知っておくこと
  - 導入した本体・設定・会話記録・一時ファイルは「harness」フォルダーの中に置きます。パソコン全体には何も入れません。
  - Windows で作業フォルダーを省略した時は、AppContainer サンドボックスの書き込み権限（WRITE_DAC）を確実に満たすため、
    ユーザーホーム直下の英数字フォルダー（`%USERPROFILE%\yasakani_workspace`）を既定にします（ユーザー名に日本語などが
    含まれる場合は `harness\workspace` を使います）。以前 `harness\workspace` を使っていた設定は自動で移行します。
    `--workspace` で任意の英数字フォルダーも指定できます。
  - すでに DeepSeek Harness を使っていても、その設定や会話には触りません（別のフォルダー、別のポート番号で動きます）。
  - モデルとのやりとりは、このパソコンの中だけで行われます（127.0.0.1）。DeepSeek 社や外部 npm レジストリへの送信
    （OTel テレメトリ・利用状況解析・評価ボタン・セッションログのアップロード・パッケージ一覧送信・DeepSeek アカウント連携・
    DeepSeek クラウド検索／API・プラグイン管理画面／npm 検索）は、環境変数 `DSH_TELEMETRY_DISABLED=1` と 20 個のプラグイン
    無効化パッチ（＋タイトル生成 LLM 無効化）で起動時に完全に停止しています（匿名ユーザー ID ファイルも作成しません）。
    また、ローカル中継サーバーが未登録の DeepSeek クラウド検索ツール（`web_search`）を取り除きます（ローカル HTTP 取得の
    `web_fetch` はそのまま使えます。モデルに Web ページを取得させると、その通信だけは外に出ます）。
  - 対応モデル：Qwen4-35B-A3B（12 / 16 / 24 / 32 GB 各プロファイル、`qwen4_vision_q8.yskn` があれば画像対応、`yskn_qwen4.dll`
    を自動選択）、Qwen3.8-27B（品質・最速・最高品質・軽量〔12 GB〜〕）、Inkling-2 Mini（`inkling_2_mini_vision.yskn` があれば
    画像対応）、Gemma 4 31B（3-bit）。モデルを 2 つ以上入れてある時は、入力欄の下のモデル名のボタンで切り替えられます
    （GPU に載せかえるので、10 秒ほどかかります）。各モデルの文脈長（`yasakani.json` の `max_ctx`）はモデルごとに独立して反映されます。
  - `--loop 2..3`（LOOPthinking モード）は Qwen3.8-27B / Qwen4-35B-A3B に対応しています（Gemma 4・Inkling-2 には適用しません）。
    アダプター（Qwen3.8-27B：`ckpt_200.safetensors`、Qwen4-35B-A3B：`ckpt_best.safetensors`）は `--loop-adapter`、
    `<モデルフォルダー>/loop_adapter/`、`<モデルフォルダー>/`、`models/loop_adapter/`、`~/.cache/yasakani/loop_adapters/`
    （Qwen3.8：`v3.1/`、Qwen4：`qwen4_v2.2/`・`qwen4_v1.0/`・`qwen4/`）の順に探します。
  - モデルがファイルを書きかえてよいかどうかは、入力欄の下で選べます（読み取り専用／作業フォルダーへの書き込み）。
    モデルはコマンドも実行できます。大事なファイルのある場所を作業フォルダーにする時は、気をつけてください。
  - 最初は、一番長く考える設定（思考量 high）です。入力欄の下のモデル名のボタンから変えられます。
  - 1 回の返事の上限（最大 98,304 トークン、短い文脈では文脈長に応じた上限）と思考予算（`thinking_budget`）はモデルごとの
    文脈長に合わせて自動調整されます。文脈長が 104,025 トークン以下のモデル（Inkling-2 32K・Gemma 4 64K など）では、
    DeepSeek Harness の自動要約プラグイン（`compaction-basic`）の余白（`headroomTokens`）も各プリセットで文脈長に比例して
    自動縮小するため、会話が長くなってもエラーにならずに要約して続けられます。
  - 画面に出る速さ（tok/s）は DeepSeek Harness が計算した値で、YASAKANI の測定とは数え方が違います。
    速さは、クイックスタートの「速さを測る」で確認してください。
  - DeepSeek Harness は試験版（0.2.1-rc.2）に固定しています。配布元（npm）から消えると、入れられなくなります。
  - 配布ファイルにはコード署名がありません。Windows が警告を出したら、発行元と入手先を確認したうえで実行してください。

確認したこと（Windows 11 と RTX 5090 のパソコン 1 台）
  会話、ファイルの読み書きと編集、コマンドの実行、考えている様子の表示、書きかえの許可をたずねる動き、長い会話（要約と続行）、
  日本語の表示、複数モデルの切り替え、考える量の上限、Node.js の自動取得。通信を見張った試験では、このパソコンの外への接続は 0 件でした。

確認していないこと
  Python も Node.js も入っていないまっさらな Windows、RTX 5090 以外の GPU、1 回のツールの結果だけで文脈より大きくなる場合。

ライセンス
  YASAKANI の部分（START_HARNESS.cmd と harness_files\harness.py）は Apache License 2.0 です。
  日本語の表示プラグインは、DeepSeek Harness の画面の文を訳した物で、MIT License です（プラグインフォルダー内の LICENSE）。
  DeepSeek Harness と Node.js は同梱していません。それぞれのライセンスで、配布元から入ります。

English
-------
A starter that opens an agent screen in your browser, run by the model on this computer. The model reads and writes files
in a work folder and runs commands to do what you ask.

The screen is DeepSeek Harness (open-source software by DeepSeek, MIT license; https://github.com/deepseek-ai/deepseek-harness),
used unchanged. YASAKANI adds a settings file, a local loopback relay, and a Japanese language pack, nothing else.
YASAKANI is an independent project, not affiliated with DeepSeek; this combination is not an official product.

How to use
  1. Run the quickstart first (START.cmd of yasakani-quickstart-0.7.4.zip), to the end.
     (You can also start DeepSeek Harness directly from the "Agent" tab of the quickstart browser page.)
  2. Unpack this zip into the quickstart folder or next to it (a plain ASCII path).
  3. Double-click START_HARNESS.cmd. The screen opens in your browser.
     (Use `--workspace DIR` to pick a specific ASCII work folder, or `--model NAME` to pick the initial model.)
  4. To stop, press Ctrl+C in the black window.

What START_HARNESS.cmd does
  - finds the engine (`yskn.dll` / `yskn_qwen4.dll`), Python environment (venv) and models the quickstart installed
    (nothing of the quickstart is changed)
  - if there is no Node.js 24 or newer, fetches Node.js from nodejs.org into this folder only (about 37 MB, SHA-256 checked)
  - on first use, installs DeepSeek Harness 0.2.1-rc.2 from npm (about 600 packages, about 730 MB; pinned by lockfile and checksums)
  - starts the model server using the quickstart's installed yasakani package behind a local loopback relay
  - starts DeepSeek Harness and opens the screen in your browser

Good to know
  - Everything the starter installs (DeepSeek Harness, Node.js, settings, session records, temporary files) is kept inside the
    folder "harness". Nothing is installed system-wide.
  - On Windows, the default work folder is `%USERPROFILE%\yasakani_workspace` (when the user profile path is plain ASCII) so
    that the Windows AppContainer sandbox has full WRITE_DAC permission without Win32 error 5 (falling back to `harness\workspace`
    for non-ASCII user paths; previous `harness\workspace` entries are migrated automatically). Pass `--workspace DIR` to override.
  - A DeepSeek Harness you already use is not touched: this one has its own folders and its own port.
  - Everything between the screen and the model stays on this computer (127.0.0.1). All DeepSeek outbound features and external
    registry lookups (OTel telemetry, product analytics, feedback buttons, session-log upload, package inventory upload, DeepSeek
    account login, DeepSeek cloud LLM/search providers, and npm plugin manager / registry lookups) are disabled at boot via
    `DSH_TELEMETRY_DISABLED=1` and 20 disabled plugin rows (plus `session-title-llm`; no `.anonymous-user-id` is created).
    The local relay also strips the unregistered DeepSeek cloud `web_search` tool while keeping local HTTP `web_fetch` intact
    (if you let the model fetch a web page, only that request leaves the computer).
  - Supported models: Qwen4-35B-A3B (12 / 16 / 24 / 32 GB profiles, image input when `qwen4_vision_q8.yskn` is present,
    automatically selecting `yskn_qwen4.dll`), Qwen3.8-27B (quality, fastest, max-quality, lightweight for 12 GB+),
    Inkling-2 Mini (image input when `inkling_2_mini_vision.yskn` is present), and Gemma 4 31B (3-bit). With two or more models
    installed, the model button switches between them (reloading the GPU takes about 10 seconds), preserving each model's own
    `max_ctx` context window independently.
  - `--loop 2..3` (LOOPthinking mode) applies to Qwen3.8-27B and Qwen4-35B-A3B (never passed to Gemma 4 or Inkling-2).
    The adapter (`ckpt_200.safetensors` for Qwen3.8-27B, `ckpt_best.safetensors` for Qwen4-35B-A3B) is searched in
    `--loop-adapter`, `<model-dir>/loop_adapter/`, `<model-dir>/`, `models/loop_adapter/`, and
    `~/.cache/yasakani/loop_adapters/` (`v3.1/` for Qwen3.8-27B, `qwen4_v2.2/`, `qwen4_v1.0/`, or `qwen4/` for Qwen4-35B-A3B).
  - "Read Only / Workspace Write" under the message box decides whether the model may change files. The model can also run
    commands. Take care when the work folder holds files that matter.
  - A new session starts with the model's longest thinking setting (high). The button with the model name, under the message
    box, changes it.
  - Per-model reply caps (up to 98,304 tokens) and `thinking_budget` scale automatically to each model's context window so
    thinking closes before `max_tokens`. For shorter-context models (<= 104,025 tokens, such as Inkling-2 32K or Gemma 4 64K),
    `compaction-basic` `headroomTokens` is also scaled proportionally across all DeepSeek Harness presets so automatic compaction
    works cleanly without headroom errors.
  - The speed on the screen (tok/s) is computed by DeepSeek Harness and is not counted the way YASAKANI measures. Use "measure
    the speed" of the quickstart for that.
  - DeepSeek Harness is pinned to a release candidate (0.2.1-rc.2). If it is removed from npm, it can no longer be installed.
  - The files are not code-signed. If Windows shows a warning, check the publisher and the source before you run them.

What was checked (one PC with Windows 11 and an RTX 5090)
  Chat, reading, writing and editing files, running commands, the live view of the thinking, asking before a change, a long
  conversation (summary and continuation), the Japanese screen, switching across models, the limit on the thinking, fetching
  Node.js. In the tests that watched the network there were 0 connections to outside this computer.

What was not checked
  A fresh Windows with neither Python nor Node.js, GPUs other than the RTX 5090, a single tool result larger than the context.

License
  The YASAKANI parts (START_HARNESS.cmd and harness_files\harness.py): Apache License 2.0.
  The Japanese language pack plugin is a translation of the screen texts of DeepSeek Harness: MIT License (see LICENSE in the
  plugin folder). DeepSeek Harness and Node.js are not included; they are installed from their own sources under their own licenses.
