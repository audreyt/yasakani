YASAKANI quickstart 0.7.4
=========================

日本語
------
Windows 11 および Linux（NVIDIA RTX 1 枚）で、YASAKANI をすぐに試すための起動ファイルです。動作を確認したのは RTX 5090 です。

使い方
  - Windows: この zip を C:\yasakani のような英数字だけの場所に展開し、START.cmd をダブルクリックします。
  - Linux: リポジトリ直下の ./START.sh を実行します（Python 3.10 以上とビルド済み libyskn.so または YASAKANI_DLL を使用）。
  1. 初回起動時は、黒い画面で番号を入力しなくてもブラウザーのセットアップウィザード（#setup）が自動で開きます。
     ハードウェア確認・全 10 モデル選択（Qwen4-35B-A3B 4 ティア〔32 GB 最高品質 / 24 GB 高品質 / 16 GB バランス / 12 GB コンパクト〕・
     品質 / 最速 / 最高品質 / 軽量〔12 GB〜〕 / Inkling-2 Mini〔試験的〕 / Gemma 4 31B〔3-bit・試験的〕）・
     保存先フォルダー変更・ハードウェア再スキャン・進捗バー付きダウンロード（速度・残り時間・SHA-256 検証・中断再開対応）・
     点検（info・verify・selfcheck）まで画面内で完結します。
  2. 点検まで済むと、次からは START.cmd（または ./START.sh）を開くだけで、ブラウザーのチャット画面が直接開きます。
     従来のコンソールメニューを出す時は、コマンドプロンプトや端末で START.cmd --menu（または ./START.sh --menu）と打ちます。

START.cmd / START.sh がすること
  - このパソコンの確認（Python 3.10 以上、GPU、NVIDIA のドライバー 580 以上、空き容量）
  - Windows ではエンジンの zip を公開ページからダウンロードして SHA-256 を確認（Linux では libyskn.so を自動検出）
  - このフォルダーの中に専用の Python 環境（venv）を作ってパッケージを導入
  - モデル（従来モデル約 8.4〜15.9 GB、Qwen4-35B-A3B v2 本体約 10.8〜17.9 GiB＋共有サイドカー）を Hugging Face からダウンロード（レジューム対応）
  - Qwen4-35B-A3B の共通ファイル（PLE・DFlash2・Vision・トークナイザー）は qwen4_shared/ に 1 回だけ保存し、他の Qwen4 ティアと重複ゼロで共有
  - ホスト RAM に応じて PLE を自動選択（RAM 22 GiB 以上は高精度 .ple8、16 GB 帯など 22 GiB 未満は省メモリ .ple4＋--ple-mode mmap）
  - 点検（yasakani info・verify・selfcheck）
  - ローカル専用（127.0.0.1）のブラウザー GUI と OpenAI 互換 API サーバーを起動

知っておくこと
  - Python 3.10 以上が要ります（Windows: https://www.python.org/downloads/windows/）。
  - 空き容量は 20 GB ほど要ります。
  - NVIDIA のドライバーは 580 以上が要ります（エンジンが CUDA 13 で作ってあるため）。古い時はダウンロードの前に
    案内します（https://www.nvidia.com/ja-jp/drivers/）。
  - GPU：確認したのは RTX 5090 だけです。RTX 30・40・50 シリーズで GPU のメモリが 12 GB 以上のカードでも
    動くように作ってあります（最適化・実機確認は RTX 5090 のみ）。12 GB 帯（16 GB 未満）では軽量モデル（8.4 GB）、
    16 GB 帯では最速モデルまたは軽量モデルを使い（品質・最高品質・Inkling-2 Mini・Gemma 4 31B は 24 GB 以上が必要）、
    文脈の長さは空きメモリから自動で決めます（全モデル共通の 4 ビット RotG4 KV キャッシュ）。AMD・Intel の GPU と Mac には対応していません。
  - 「先読みあり・なしを比べる」（lookahead_check.py）は、同じ 4 つの課題を先読みなしと出荷時の設定で比較します。
  - ブラウザーの画面（chat.html）はこのパソコンの中だけで動きます（127.0.0.1・外部 CDN 不使用・厳格な CSP）。会話はどこにも送られません。
    テーマ（Dark / Light / High Contrast）と日英表示は右上のボタンでいつでも切り替えられます。
    ・「チャット（#chat）」：開閉式サイドバー（全文検索・ピン留め・名前変更・フォルダ/タグ分類・IndexedDB 自動保存・
      JSON / JSONL / Markdown の入出力）、編集/再生成で履歴を残すツリー分岐会話（< 1 / 2 > 切替）、
      オフライン内蔵シンタックスハイライト（行番号・コピー・スニペット保存）、思考時間・トークン数表示付きの折りたたみ思考ブロック、
      画像・コードファイル添付、右ドロワーの設定・プリセット画面（温度・top_p・top_k・min_p・思考予算・停止文字列・
      構造化出力 response_format〔Plain Text / JSON Object / JSON Schema〕）を備えています。
    ・Qwen3.8 LOOPthinkingモード（Loop T=1〜3）：上部バーの Loop ピルから T=1（標準 64L）・T=2（80L）・T=3（96L）を
      1 クリックで切り替えられます。初回のみ MIT アダプター（約 251 MB）を自動取得・SHA-256 検証します。
    ・「診断・計測（#diag）」：ライブ VRAM メーター＆推移スパークライン、先読み受容率リング、平均 τ、キャッシュヒット率、
      ワンクリック環境診断（GitHub Issue 用レポートコピー付き）、通常生成＆編集コピーのスピード測定、リクエスト履歴表、
      ライブ /metrics ビューアを備えています。
    ・「エージェント & API（#agent）」：DeepSeek Harness 1 クリック起動（テレメトリ・プラグイン管理・DeepSeek クラウド連携の 20 プラグイン無効化＋
      追加 VRAM ゼロ）、ツール呼び出しプレイグラウンド（内蔵モックツール・カスタム JSON ツール・tool_choice・1 クリックでモック結果を返して続行）、
      Python SDK・curl・Claude Code・Continue / Cursor / Open WebUI 向けの設定スニペットをそのままコピーできます。
    ・「セットアップ（#setup）」＆モデルドロワー：ハードウェア確認・再スキャン・保存先フォルダー変更・全 10 モデルの 1 クリック導入と切り替え・更新確認を行えます。
    ・Qwen4-35B-A3B（LNORD MoE・32/24/16/12 GB 向け 4 ティア）：Layer-1 PLE（.ple8 / .ple4）をホスト RAM へ逃がし、
      単体 GPU 1 枚で最大 1M RotG4 文脈・DFlash2 先読み・Vision Q8（画像入力、Pillow 自動確認）に対応します。
      #setup・モデルドロワー・--model qwen4-35b-a3b-balanced-16gb 等から 1 クリック導入でき、共通サイドカーは
      models/ の外にある qwen4_shared/ に 1 回だけ保存してハードリンク（非対応ドライブでは相対パス参照）で共有します。
      手元の変換済みフォルダーも START.cmd --model-dir <フォルダー>（Linux では ./START.sh --model-dir <フォルダー>）で起動でき、モデルドロワーから他モデルへの切替も可能です。
    終わる時は画面の「終了」ボタンを押すか、起動ウィンドウで Enter を押します。START.cmd が正常に終わると黒い画面は自動で閉じ、エラー時のみキー待ちになります。
  - 入れた物は全てこのフォルダーの中に置きます。パソコン全体には何も入れません。やめる時はこのフォルダーを消すだけです。
  - Windows の配布ファイルにはコード署名がありません。警告が出たら発行元と入手先を確認したうえで実行してください。
  - 途中で止めた時も、もう一度 START.cmd（または ./START.sh）を実行すれば済んだ手順は飛ばして続きから始まります。
  - 新しい版の確認：起動のたびに github.com に問い合わせます（1 時間に 1 回まで）。問い合わせるのは、メニューを
    出す前か、ブラウザーの画面を直接開く前です（問い合わせる前に表示します。送るのは最新の版を聞くリクエスト 1 回だけで、このパソコンの情報は送りません）。
    新しい版がある時は画面に「更新する」ボタンが出ます。「y」と答えるかボタンを押すまで何も変えません。
    画面のモデル管理画面の「更新を確認」を押すと、その場で 1 回だけ問い合わせます
    （押した時だけ。--no-update-check の時も使えます）。
    更新すると今の起動ファイルを backup フォルダーに控え、エンジンとパッケージを入れ直します（モデルはそのまま）。
    今すぐ確認する：メニューの 7 か START.cmd --action update
    前の版に戻す：START.cmd --action rollback
    確認を止める：START.cmd --no-update-check（戻す時は --update-check）
  - Inkling-2 Mini（試験的・24 GB 以上）は画像も読めます（ブラウザー画面の「画像」ボタン）。0.3.4 までに取得したフォルダーに
    画像ファイル（約 0.64 GB）を足す時は START.cmd --image-file です。画像には Pillow が必要で、環境へ自動導入します。
  - 手で入れる手順と詳しい説明は https://github.com/yasakani-dev/yasakani にあります。

English
-------
A starter for running YASAKANI locally on Windows 11 or Linux with one NVIDIA RTX card (tested on the RTX 5090).

How to use
  - Windows: unpack this zip to a plain ASCII path such as C:\yasakani and double-click START.cmd.
  - Linux: run ./START.sh from the repository root (requires Python 3.10+ and built libyskn.so or YASAKANI_DLL).
  1. On first run, the browser Setup Wizard (#setup) opens automatically with no terminal prompts: check GPU/driver/RAM/disk,
     pick any of the 10 models (4 Qwen4-35B-A3B tiers [32 GB max-quality, 24 GB quality, 16 GB balanced, 12 GB compact],
     plus quality, speed, max, light [12 GB+], Inkling-2 Mini [experimental], Gemma 4 31B [3-bit experimental]),
     change the storage folder or re-scan hardware anytime, watch resumable download & SHA-256 verification progress
     (with moving-average MB/s and ETA), inspect verification badges (info, verify, selfcheck), and launch straight into Chat.
  2. Once checks have passed, double-clicking START.cmd (or running ./START.sh) opens the browser workspace directly.
     For the classic console menu, run START.cmd --menu (or ./START.sh --menu).

What START.cmd / START.sh does
  - checks this computer (Python 3.10+, NVIDIA GPU, driver 580+, free disk space)
  - on Windows: downloads the engine zip from GitHub Releases and checks SHA-256 (on Linux: detects libyskn.so)
  - creates a private Python venv inside this folder and installs the yasakani package
  - downloads the selected model (about 8.4 to 15.9 GB for Qwen3.8/Inkling-2/Gemma 4, or 10.8 to 17.9 GiB v2 weights + shared sidecars for Qwen4-35B-A3B) from Hugging Face with resume support
  - stores shared Qwen4-35B-A3B sidecars (PLE, DFlash2, Vision, tokenizer) once in qwen4_shared/ outside models/ so switching tiers uses zero duplicate downloads
  - automatically picks Host RAM PLE mode (>= 22 GiB RAM: .ple8; < 22 GiB RAM such as 16 GB PCs: smaller .ple4 + --ple-mode mmap)
  - runs integrity checks (yasakani info, verify, selfcheck)
  - launches the local-only (127.0.0.1) browser workspace and OpenAI-compatible API server

Good to know
  - Python 3.10 or newer is needed (Windows: https://www.python.org/downloads/windows/).
  - About 20 GB of free disk space is needed.
  - NVIDIA driver 580 or newer is needed (the engine is built with CUDA 13; https://www.nvidia.com/en-us/drivers/).
  - GPU: tested on the RTX 5090; built for RTX 30, 40 and 50 series cards with 12 GB+ VRAM (12 GB: lightweight model;
    16 GB: fastest or lightweight; 24 GB+: all 6 models). Context length scales automatically from free VRAM using
    the unified 4-bit RotG4 KV cache. AMD/Intel GPUs and Macs are not supported.
  - "Compare look-ahead on and off" (lookahead_check.py) compares the same four tasks with look-ahead off vs default.
  - The browser workspace (chat.html) runs on 127.0.0.1 only with zero external CDNs and strict CSP. Conversations stay on your machine.
    Switch Dark / Light / High-Contrast themes and JA / EN language anytime from the top bar.
    - Chat (#chat): collapsible sidebar (full-text search, pins, inline rename, folders/tags, IndexedDB storage, JSON/JSONL/Markdown
      import & export), branching conversation trees (Edit & Branch, Regenerate & Branch, < 1 / 2 > switcher), offline syntax highlighting
      with line numbers and snippet download, collapsible reasoning timer, image & code file attachment, and slide-over Settings & Presets
      drawer (presets, sampling controls, thinking budget, stop sequences, and structured output response_format: Plain Text / JSON Object / JSON Schema).
    - LOOPthinking mode (T=1..3) for Qwen3.8: pick T=1 (64L), T=2 (80L), or T=3 (96L) from the top bar pill;
      first use auto-downloads and SHA-256 verifies the optional MIT adapter (~251 MB).
    - Diagnostics (#diag): live VRAM meter & timeline sparkline, speculative acceptance ring, average tau, prompt cache hit ratio,
      1-click diagnostics runner with copyable Markdown report, in-browser prose & edit-copy speed benchmark, request timing history,
      and live /metrics inspector.
    - Agent & API (#agent): 1-click zero-telemetry DeepSeek Harness launcher (20 telemetry, plugin-manager & DeepSeek-cloud plugins disabled, zero extra VRAM),
      interactive Tool-Use Playground (built-in mock tools, custom JSON tools, tool_choice, 1-click mock tool continuation),
      and copyable snippets for Python OpenAI SDK, curl, Claude Code, and Continue / Cursor / Open WebUI.
    - Setup (#setup) & Model drawer: inspect and re-scan hardware, change the storage folder, 1-click download and switch any of the 10 models (including all 4 Qwen4-35B-A3B tiers), and check for updates.
    - Qwen4-35B-A3B (LNORD MoE, 4 tiers for 32/24/16/12 GB GPUs): offloads Layer-1 PLE (.ple8 / .ple4) to Host RAM so one GPU
      supports up to 1M RotG4 context plus optional DFlash2 speculative decoding and Vision Q8 image input (checks Pillow availability).
      Install in 1 click from #setup, the Model drawer, or --model qwen4-35b-a3b-balanced-16gb; shared sidecars live once in qwen4_shared/
      and are hardlinked (or referenced via relative paths in yasakani.json on exFAT/cross-device drives) with automatic reverse-seeding from existing local folders.
      Launch any custom converted folder via START.cmd --model-dir <folder> (or ./START.sh --model-dir <folder>); the Model drawer stays unlocked for switching.
    To stop, click Quit in the page or press Enter in the launcher window. When START.cmd ends cleanly the window closes automatically.
  - Everything stays inside this folder; nothing is installed system-wide. Delete the folder to remove it.
  - Windows release files are not code-signed. Verify the publisher and source before running if SmartScreen prompts.
  - If stopped halfway, re-run START.cmd / ./START.sh to skip finished steps and resume.
  - New versions: at every start (at most once an hour) START.cmd asks github.com for the latest version, before showing
    the menu or opening the browser directly (one request, nothing about this computer is sent). Nothing changes until you confirm.
    "Check for updates" in the Model tab of the page asks at once, one request, only when you press it
    (also with --no-update-check).
    Updates back up the current start files to backup/ and reinstall the engine and package (models are kept).
    Check now: menu 7 or START.cmd --action update. Roll back: START.cmd --action rollback.
    Disable automatic checks: START.cmd --no-update-check (re-enable: --update-check).
  - Inkling-2 Mini (experimental, 24 GB+) supports image input via the Image button (requires Pillow, installed automatically;
    add the ~0.64 GB vision file to older folders with START.cmd --image-file).
  - Full documentation and manual steps: https://github.com/yasakani-dev/yasakani

License: Apache License 2.0 (see the repository).
