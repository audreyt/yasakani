# YASAKANI（ヤサカニ）

[English](README.md) · 日本語

<a name="これは何か"></a>

YASAKANI は Windows・Linux PC の NVIDIA RTX 1枚で **Qwen3.8-27B** と **Qwen4-35B-A3B**（および試験的に **Inkling-2 Mini**・**Gemma 4 31B**）を高速に動かすローカル推論エンジンです（開発者の実機検証は RTX 5090 のみ）。初回セットアップからブラウザーだけで完結でき、チャット・会話分岐・診断テレメトリ・ファイル添付編集をネット接続なしで使えます。Cursor・Cline・Continue・Claude Code などの開発ツールからも OpenAI 互換 API（`http://127.0.0.1:8765/v1`）でそのまま接続できます。

* **v0.7.4 の主な更新**：
  * **Qwen4-35B-A3B 12 GB 向けホスト RAM 退避・VRAM キャッシュ＆131K 超プリフィル復帰（[#75](https://github.com/yasakani-dev/yasakani/pull/75)・[#77](https://github.com/yasakani-dev/yasakani/pull/77)・[#78](https://github.com/yasakani-dev/yasakani/pull/78)・[#79](https://github.com/yasakani-dev/yasakani/pull/79)・[#82](https://github.com/yasakani-dev/yasakani/pull/82)・[#94](https://github.com/yasakani-dev/yasakani/pull/94)・`@Albrod`）**：任意有効の `--host-expert-layers {auto,off,N}`・`--expert-cache {off,auto,S}`（デコード＋プリフィル参照）・`--vram-budget-mib M`・`YSKN_Q4_PF_TILE64={host,1}`（CUDA `sm_80+` 64 ペアプリフィル）・`YSKN_Q4_PLE_PIPELINE=1`（および未使用 CUDA GDN Z コピー削除）を追加しました。既定 OFF で既存環境に影響せず、6 機能全て標準経路との出力ビット完全一致（`max_abs = 0.0`）を確認済みです。また `--max-ctx > 131072` でも 64 行作業領域のまま 512 トークン単位のプリフィルへ復帰しました（`#94`）。
  * **長時間エージェント・並列キャンセル・ネイティブ数値／同期修正（[#81](https://github.com/yasakani-dev/yasakani/pull/81)・[#84](https://github.com/yasakani-dev/yasakani/pull/84)・[#85](https://github.com/yasakani-dev/yasakani/pull/85)・[#86](https://github.com/yasakani-dev/yasakani/pull/86)・[#87](https://github.com/yasakani-dev/yasakani/pull/87)・[#88](https://github.com/yasakani-dev/yasakani/pull/88)・[#89](https://github.com/yasakani-dev/yasakani/pull/89)・[#90](https://github.com/yasakani-dev/yasakani/pull/90)・`@Albrod`・`@eliask`・`@takebee-eng`、関連 [#80](https://github.com/yasakani-dev/yasakani/issues/80)・[#83](https://github.com/yasakani-dev/yasakani/issues/83)）**：クライアント切断復帰と画像ターン後の会話保持（`#84`）・16 ターン超での全文再読込解消（`YASAKANI_Q4_COMMITTED_TURNS=1` 任意化、`#85`）・`--parallel >= 2` ソロプリフィル中の誤キャンセル停止修正（`#81`、`#80` 解決）・SystemOne 画像引数修正（`#87`）・通知テスト安定化（`#86`）・CUDA / Vulkan の PLE 共有メモリ同期修正（`#88`）・FP32 順序保存 GPU argmax（`#89`）・差分数値診断 `yasakani.qwen4_qualify`（`#90`）を統合しました。3 世代 `yskn_qwen4.dll`（`38,811,136` B・42 シンボル・cuBLAS / `VCOMP140.DLL` 非依存）と `yasakani-harness-0.7.4.zip`（`158,658` B）を更新します（`yskn.dll`・`yskn_inkling2.dll` は `0.7.3` と同一、取得済みモデルの再取得は不要です）。
* **v0.7.3 の主な更新**：
  * **連続コーディングセッションのプレフィックスキャッシュ再利用修正（OpenCode / Claude Code / Roo Code）**：同一セッション中にキャッシュが外れて全文再読込が発生していた 6 つの複合要因を解消しました。① `yskn_qwen4.dll` に追加 GPU VRAM `0` B の 4 スロット・ホストピン留め再帰状態リング（チャンク分割を変えずに自然境界でスナップショット保存）を実装し、全 40 層の GDN＋10 層の疎 QSA＋DFlash2 KV を対象位置へ正確に巻き戻す `yskn_q4_truncate` を有効化しています。② Qwen4 チャットテンプレートの BPE 境界対称化（説明文つき `<tool_call>` や `<think></think>` 境界）と 16 件 LRU 確定トークン保持テーブルにより、クライアント側で `reasoning_content` の省略や JSON 引数の再整形が行われても確定済みトークン列を引き継ぎます。③ 先読みバッチの単発 `</tool_call>` 切り詰め・`--parallel 1` での `ConvCache` 既定有効化（空き RAM `12 GiB` 以上で `1024` MiB 自動確保・`@explore` 等の裏タスク割り込みからの即時復帰）・最長一致プレフィックス優先の `SlotScheduler`、および正確な `cache_read_input_tokens` を返す `/v1/messages` `message_start` 遅延送出を導入しました。
  * **全 4 モデル系統のネイティブ＆Python ランタイム安定性修正**：3 世代 Windows 版の全 3 エンジン DLL を全て cuBLAS / `VCOMP140.DLL` 非依存で更新しました。`yskn_qwen4.dll`（`38,023,680` B・42 シンボル：画像入力後の DFlash2 RoPE 位置補正・RDNA 4 FP8 `M > 1` 同期・`--loop` > 1 入力保持・日本語パス対応・Vulkan バックエンド状態整合）・`yskn.dll`（`55,880,192` B・107 シンボル：`EngineGemma4` の 4 スロットホストピン留めスナップショット＆`commit` 先頭行ロジット修正・`Engine35` 4 スロット化＆`--steer`/`--loop` 変更時キャッシュ無効化・`steer_hook.cu` の `steer_v2` CAST 対応・`yskn_v2_*` 修正・日本語パス対応）・`yskn_inkling2.dll`（`29,408,768` B・91 シンボル：巻き戻し時の DFlash2 KV＆境界同期・TP=2 DFlash2 ガード・複数行隠れ状態取得・`steer_v2` CAST）に加え、`yasakani-harness-0.7.3.zip`（`158,657` B）と Python ランタイム／マルチモーダル／SSE／Quickstart の 17 項目を修正しています（取得済みモデルの再取得は不要です）。
* **v0.7.2 の主な更新**：
  * **AMD RDNA 4（`gfx12`）Qwen4 入力読込 約 2 倍＆デコード高速化（[#72](https://github.com/yasakani-dev/yasakani/pull/72)・`@avocadori`）**：RDNA 4（`YSKN_HIP_RDNA4`）向けに FP8 E4M3 WMMA 入力読込（Dense GEMM・HC・疎 QSA アテンション、`YSKN_Q4_RDNA4_FP8=0` 無効化スイッチと `EngineQwen4` 破棄時 VRAM 解放を整備）、Q8 厳密再計算つき 2-bit スクリーニング LM Head、1 ローンチ `M=1` GDN、`gfx12` DPP/permlane シャッフル、16 行検証窓、HIP グラフ／Chunk-64 WY 再有効化を統合しました（マージ後に NVIDIA CUDA `sm_80+` ビルド修正・RDNA 4 `T=9..16` MoE ルーター修正・`-ffast-math` NaN 判定保護・専用バリアスロット分離を実施）。寄稿者 `@avocadori` 氏による Radeon AI PRO R9700（`gfx1201`・ROCm 7.14・300 W・`qwen4-35b-a3b-max-quality-32gb`）実機報告では、8K / 128K 入力読込が `4,319 / 4,009 → 8,803 / 7,873 tok/s`（**約 2.0 倍**）、DFlash2 通常生成が `186.7 → 228.1 tok/s`（コード生成 `298.2`・140 行編集 `547.2 tok/s`）、先読みなし `M=1` も `130.9 → 156.6 tok/s` へ向上しています（開発者は Linux ROCm 6.4.1 `gfx1201`/`gfx1100` クロスビルド＆Wave32/LDS 監査済み、物理 Radeon 実機は開発者未検証）。
  * **コミュニティ PR 4 本統合（`#68`・`#69`・`#70`・`#71`・`@audreyt`）**：
    * **`/v1/systemone`・`/v1/clairic`＆`/v1/extract`・`x-verbatim-in` 文法（[#68](https://github.com/yasakani-dev/yasakani/pull/68)）**：順序バイアス低減（`debias="independent"`）とルーブリック採点を行う `POST /v1/systemone`、構造化エビデンス抽出の `POST /v1/clairic`・`POST /v1/extract`、および JSON Schema での厳密引用制約 `x-verbatim-in`（`grammar.py`）を追加しました。
    * **`steer_v2` 条件付き活性化ステアリング（CAST・[#69](https://github.com/yasakani-dev/yasakani/pull/69)）**：Qwen4 の `--steer` を条件付きゲート制御（`steer_v2`）へ拡張し、`yskn_qwen4.dll` に 3 件の C99 ABI（`yskn_q4_steer_stats`・`yskn_q4_steer_reset_stats`・`yskn_q4_steer_test_apply`、計 42 シンボル）と非ブロッキングの `/health` リセット保護を追加しました。
    * **ストリーミング OpenCC 出力変換（[#70](https://github.com/yasakani-dev/yasakani/pull/70)）＆ 任意ビルドの Vulkan 1.3 Qwen4 ソースバックエンド（[#71](https://github.com/yasakani-dev/yasakani/pull/71)）**：全 4 モデル系統で構造化 JSON や生ツール呼び出しを壊さずに文字種変換する `--opencc` / `YASAKANI_OPENCC`（任意パッケージ）と、独立 CMake でビルドできるネイティブ Vulkan 1.3 Qwen4 バックエンド（`src/qwen4_vk/`・GLSL コンピュートシェーダー・`steer_v2` CAST・macOS `.dylib` 検出・`llvmpipe` 等の CPU ラスタライザー除外。寄稿ソースバックエンドで開発者の物理実機は未検証）を統合しました。
  * **Qwen4 DFlash2 自動オフ廃止 ＆ Looped-Qwen4 v2.2 アダプター対応（[#73](https://github.com/yasakani-dev/yasakani/issues/73)）**：実行中の速度比較による DFlash2 自動無効化を廃止し（`python/yasakani/core/draft_policy.py`）、CUDA グラフ再キャプチャ・長文脈・`temperature > 0`・`PLE_MMAP` で DFlash2 が勝手に永久オフになる不具合を解消しました（起動前の VRAM 計画とステップ整合性ガードは維持）。また [#73](https://github.com/yasakani-dev/yasakani/issues/73) に対応し、`sliderforthewin/Looped-Qwen4-35B-A3B` をコミット固定の `v2.2`（`bdabe89eb9e7092e92821529d646ede5bf5c368d`・`48.9 MiB`・SHA-256 `c1c81ce74de1d82389cdc172cbd4ff01404f2877853b45532389dcbdbb0f54cc`）へ更新しつつ既存の `v1.0` キャッシュ互換も維持しています。3 世代 `yskn_qwen4.dll`（`38,002,176` B・42 シンボル）と `yasakani-harness-0.7.2.zip`（`158,657` B）を更新します（`yskn.dll` は `0.7.0`、`yskn_inkling2.dll` は `0.7.1` と同一。取得済みモデルの再取得は不要です）。
* **v0.7.1 の主な更新**：
  * **Qwen4-35B-A3B・Looped-Qwen4 のホスト RAM 会話キャッシュ対応（`serve --conv-cache-mib`・[#65](https://github.com/yasakani-dev/yasakani/pull/65)・[#66](https://github.com/yasakani-dev/yasakani/pull/66)・`@Albrod`）**：`--conv-cache-mib` を汎用契約 `yasakani.conv_cache` へ共通化し、`yskn_qwen4.dll` に状態保存 v3 ABI（`yskn_q4_state_version`・`yskn_q4_state_bytes/save/restore`・`yskn_q4_host_pinned/_free`、計 39 シンボル）を追加しました。GDN・QSA RotG4/BF16・PLE・DFlash2 リング・ハイブリッド先読み履歴に加え、Looped-Qwen4（`--loop T`）の追加パス状態と `<think>` 確定フラグまで丸ごとピン留めホスト RAM へ保存し、読み込み固有 ID と CRC32C を検査した上でビット完全一致で復元します。待機中にクライアントが切断した依頼でエンジン内の会話がリセットされる問題も修正しました。寄稿者 `@Albrod` 氏による RTX 3090（24 GB・Linux・P2＋ドラフター・約 7.4K / 51K / 8.6K の 3 会話×4 ターン）実機報告では、再開時の初回応答待ちが中央値 `2.03 秒`／最大 `14.7 秒` から **中央値 `112.3 ms`／最大 `176.7 ms`** へ短縮し、`12/12` 件の完全一致が確認されています（`--loop 2` 時は中央値 `157.1 ms`。開発者手元の物理実機検証は RTX 5090 のみで RTX 30 / 40 実機は未実測です）。
  * **Windows ROCm RDNA 4 向け Qwen4 ビルド修正（[#64](https://github.com/yasakani-dev/yasakani/pull/64)・`@Parumezatizu`）＆ `selfcheck` の M=1/M=8 系統基準修正（[#67](https://github.com/yasakani-dev/yasakani/pull/67)・`@Albrod`）**：Windows ROCm SDK 構成で `<ROCM_ROOT>/lib/llvm/amdgcn/bitcode` がある場合に `--rocm-device-lib-path` を自動付与し、HIP/Clang 側デバイス関数の `__builtin_memcpy` 対応を取り込みました（Windows NVCC + MSVC 互換のため `src/qwen4/q4_loop.cu` へ `#if defined(__HIP_PLATFORM_AMD__) || defined(__clang__)` ガードを追加。寄稿者は Windows 11＋ROCm 7.14・RX 9060 XT `gfx1200` で確認、開発者は Linux ROCm 6.4.1 `gfx1201`/`gfx1100` クロスビルドで確認）。また `selfcheck.py` / `report.py` で Qwen4・Inkling-2 の新規参照ファイルに系統基準 `3.0` を書き出し、`0.7.0` 作成・キー欠落の参照ファイルも明示的なカスタム値を壊さずに系統基準で判定するよう修正しています。
  * **パッケージ同梱漏れ・Quickstart 初期診断・画像認識（Vision）・`yskn_inkling2.dll` OpenMP 非依存化**：`0.7.0` で新規 `venv` 導入時に `yasakani info failed (exit code 1)` を引き起こしていた `python/pyproject.toml` の `yasakani.core` / `yasakani.families` / `models_catalog.json` 同梱漏れを修正し、`tools/ci/run_ci.py` に `[pkg]` 検査を追加しました。Quickstart では `yasakani info`/`selfcheck` へ `--ple-mode` を渡し、検証段階での古いダウンロード進捗表示クリア・失敗ステップ表示・標準エラー診断の画面表示・Inkling-2 画像導入時の Pillow 自動導入を整えています。さらに Qwen4 の `../qwen4_shared` サイドカー自動検出と 24 GB 以上 GPU での Vision Tower 常駐維持、Inkling-2 `pack` モード画像入力、Qwen3.8 `YASAKANI_MMPROJ` 表示、Gemma 4 直接呼び出しの画像拒否、Harness の画像対応自動検出（`yasakani-harness-0.7.1.zip`）を修正し、`yskn_inkling2.dll`（`29,253,120` B）から `VCOMP140.DLL` 依存を除去して `yskn_qwen4.dll`（`37,909,504` B）とともに再ビルドしました（`yskn.dll` は `0.7.0` と同一で、取得済みモデルの再取得は不要です）。
* **v0.7.0 の主な更新**：
  * **Python 推論コア統一・データ駆動カタログ・CLI/API 共通化・汎用 `--parallel`（`python/yasakani/`）**：全 4 モデル系統を共通推論コア（`core/`・12 状態 `TurnOrchestrator` FSM・`ModelRegistry`・`families/*`）へ統一し、Inkling-2 のモンキーパッチ 4 層を全廃しました（ランナー側 `-1,934` 行削減）。データ駆動の `models_catalog.json` と汎用 `ResourcePlanner`（`TP=N`・DGX Spark `sm_121`・16 GB 自動先読み余白保護・Arm64 ページキャッシュ解放）も導入しています。あわせて宣言的オプション検査の `cli_common`（全 4 系統の非対応フラグを事前検出）、`api_common`（`AnthropicResponder` 統合と `/v1/responses` の `parallel_tool_calls=False` 中断を修正する `SingleToolGate`）、および `SlotScheduler`＋再入可能排他キャリアロジットにより `response_format`（`json_schema`）と `tool_choice="required"` の `--parallel >= 2` 並列実行を解放しました。
  * **ゼロコスト共通ネイティブコア・cuBLAS 非依存 Inkling-2・統一 v2 C99 ABI（`src/`・`include/`）**：共通ネイティブ基盤（`src/core/`・`src/prim/`・`src/kv/rotg4_codec.cuh`・`src/tp/tp2_comm`）を切り出し、Qwen4 の Windows 日本語パス読込（`CreateFileW`）を修正しました。ロックフリーの入力読込途中キャンセルとゼロコスト `--steer` も各エンジンへ展開し、重複・旧式の C++/CUDA 49 ファイルを整理しています（`-32K+` 行削減により `yskn.dll` を大幅軽量化）。さらに cuBLAS 非依存の統一 Inkling-2 エンジン（`src/inkling2/` 6 段階移植：`set_suppress`・RotG4-128 `Ink2PrefixCache`・cuBLAS 非依存 TreeDraft/Select/Commit・DFlash2・決定論的リジェクションサンプリング・UTF-8 ローダー）を完成させ、CMake から `CUDA::cublas` を完全撤廃しました（`-DYSKN_BUILD_INK2=ON`）。既存の 100% 互換 ABI＋Qwen4 検証 ABI 2 件追加（`31 → 33` シンボル）に加え、制御面 `yskn::IEngine` と統一 `include/yskn_v2_abi.h`（ABI `20000`・40 シンボル）も新設しています。
  * **全系統診断・モジュール化 Quickstart・DeepSeek Harness `0.7.0`・8 関門ローカル CI**：`selfcheck v2`（全 4 モデル系統対応・終了コード `0`/`3`/`1`/`2`）を統一し、`bench --edit` と `yasakani report` を全 4 系統へ解放しました。Quickstart を `quickstart_src/` へ分割して決定論的ビルダー `tools/build_quickstart.py --check`（`START_FILES` 6 ファイル規約）で生成する構成へ刷新しています。統一 64 MiB 本文上限と `_read_buf` SSE 修正を反映した `harness_runtime.py`（`yasakani-harness-0.7.0.zip`）や変換器共通コア（`lnord_common.py`・`vision_common.py`）もまとめました。あわせて 8 関門 CPU ローカル CI（`tools/ci/run_ci.py`）と [アーキテクチャ構成図](docs/ARCHITECTURE.md) を整備しています。品質・速度を一切落とさない大規模な設計統一リリースであり、取得済みモデルの再取得は不要です。開発者の物理実機検証は手元の RTX 5090 1 枚のみで、RTX 30・40・V100・AMD Radeon・Spark・ネイティブ Linux 実機は開発者未実測です。
* **v0.6.7 の主な更新**：
  * **Anthropic `/v1/messages`・OpenAI `/v1/responses`・`--seed`・`--steer`・`--suppress-tokens`（[#54](https://github.com/yasakani-dev/yasakani/pull/54)・[#55](https://github.com/yasakani-dev/yasakani/pull/55)・[#57](https://github.com/yasakani-dev/yasakani/pull/57)・[#61](https://github.com/yasakani-dev/yasakani/pull/61)・`@audreyt`）**：Anthropic Messages API（`POST /v1/messages`・`POST /v1/messages/count_tokens`・`/v1/messages*` 限定 `x-api-key`）と OpenAI Responses API（`POST / GET / DELETE /v1/responses`・`previous_response_id` 会話引き継ぎ・`parallel_tool_calls`）に対応しました。全 3 API 共通の `--seed` 固定リプレイ＋決定論的ツール ID、Qwen4 多段ステアリング（`--steer PATH[:scale=S,attn=A,ffn=F,norm=0|1]` / `YASAKANI_STEER`・`steer_v1` `.safetensors` と `.f32` 対応・通常と `--loop` 両対応）、および特定トークンの出力抑制（`--suppress-tokens` / `YASAKANI_SUPPRESS_TOKENS`・両エンジン対応・計 31 C ABI シンボル）も統合しています。RTX 5090 単体実測（`v2 16 GB`）で標準経路の出力は `v0.6.6` とビット完全一致（`0.000e+00`）です。
  * **AMD RDNA 4（`gfx12`）向け Qwen4 WMMA 高速経路（[#58](https://github.com/yasakani-dev/yasakani/pull/58)・`@avocadori`）**：`YSKN_HIP_ARCHITECTURES` が純 `gfx1200`/`gfx1201` の時に `YSKN_HIP_RDNA4=1` を自動有効化し、`gfx12` Wave32 WMMA カーネル（`src/hip/qwen4/q4_hip.h`）・融合 `M=1` デコード・遅延 RotG4 展開・1,024 トークン読込チャンクを実行します。寄稿者 `@avocadori` 氏による Radeon AI PRO R9700（32 GB `gfx1201`・ROCm 7.14・`qwen4-35b-a3b-max-quality-32gb`）実機測定値として、8K / 128K 入力読込 `867.4` / `725.5 → 4,317.3` / `4,007.8 tok/s`・DFlash2 生成 `119.7 → 169.4 tok/s`（先読みなし `111.7 → 131.1 tok/s`・KL `0.0175` / `0.0143`・Top-1 `99.7%` / `100%`）が報告されています（開発者手元に Radeon 実機はなく未実測です）。
  * **V100（`sm_70`）・RDNA 3 高速化、`sm_121` 読込修正（[#60](https://github.com/yasakani-dev/yasakani/pull/60)）、長周期反復ガード（[#63](https://github.com/yasakani-dev/yasakani/pull/63)）、16 GB 自動先読み保護＆WSL2 PTX 衝突予防策（[#48](https://github.com/yasakani-dev/yasakani/issues/48)）**：AMD `__syncwarp()` の workgroup メモリフェンス追加・`k_dfl_sel_walk` 語彙境界保護・`EngineGemma4` 常駐ブロック数保護・`compat/mma.h` `gfx12` 128-bit WMMA 整合・`q4_moe_lnord.cu` `s_al[]` WAR バリア追加に加え、V100 と RDNA 3 / 複合 HIP 向けの 44 KiB 未満 FP16 WMMA GDN Chunk-64 WY・FP16 WMMA 入力読込・遅延縮約 `dp4a`/`sudot4` DFlash2（RTX 5090 `SM70_SIM`・`AMD_SIM` で検証済み、物理 V100 / Radeon / Spark / RTX 30・40 は開発者未実測）と `-DYSKN_HIP_INK2=ON`・ROCm 7 `rocm-sdk` 自動検出・`/sys/class/drm` 検出を追加しました。さらに PR [#60](https://github.com/yasakani-dev/yasakani/pull/60)（`@audreyt` 氏：DGX Spark `sm_121` 等の統合メモリ GPU での `mmap` 段階転送）と PR [#63](https://github.com/yasakani-dev/yasakani/pull/63)（`@Makura0328` 氏：17〜512 トークン周期の段落ループ停止＋定型データの誤検知防止）、および 16 GB 環境で共有メモリ退避による減速を防ぐ `--draft auto` 余白保護＋オンライン速度切替と WSL2 の `libnvidia-ptxjitcompiler.so.1` 先行ロード補助＋`-DYSKN_Q4_EMBED_PTX=OFF`（[#48](https://github.com/yasakani-dev/yasakani/issues/48)）を備えます。
* **v0.6.6 の主な更新**：
  * **Qwen4-35B-A3B ロード競合＆決定性の根治（[#51](https://github.com/yasakani-dev/yasakani/pull/51)・[#52](https://github.com/yasakani-dev/yasakani/pull/52)・[#48](https://github.com/yasakani-dev/yasakani/issues/48)・[#49](https://github.com/yasakani-dev/yasakani/issues/49)・[#40](https://github.com/yasakani-dev/yasakani/issues/40)）**：`@Albrod` 氏の PR [#51](https://github.com/yasakani-dev/yasakani/pull/51)（`upload_f16_as_tau` の非同期ストリーム整合 — Windows WDDM 環境で第 0 層 Routed MoE スケールがゼロ化して出力崩壊する [#48](https://github.com/yasakani-dev/yasakani/issues/48)・[#40](https://github.com/yasakani-dev/yasakani/issues/40) の根本原因を修正）と PR [#52](https://github.com/yasakani-dev/yasakani/pull/52)（`M=2..8` HC pre-mix の決定論的 split-K 還元を CUDA / V100 / AMD HIP 互換化）を統合し、残存する legacy stream-0 同期抜け（`d_qsa_metas_`・`EngineQwen4` コンストラクタ・`Q4DFlash2`・`q4_loop`・`Q4DenseTurboWorkspace`）を全て解消しました。小 SM GPU 向け `M=8` LM Head グリッド自動調整（`min(1024, SMs * 6)`）と POSIX `fstat` 検査も追加しています。RTX 5090 単体実測（`v2 16 GB`）で `M=1` ロジットは `v0.6.5` とビット完全一致（`0.000e+00`）、`M=5` 反復差は `7.84e-01` から **`0.000e+00`** へ収束しました。
  * **`temperature > 0` 無劣化 DFlash2 投機サンプリング**：Qwen4-35B-A3B で `temperature > 0` 時も DFlash2・ハイブリッド先読みを有効化する厳密リジェクションサンプリング（Leviathan et al. 定理 1、`spec_sample=1`、追加 VRAM 0）を実装しました（`temperature = 0` 経路は無変更）。RTX 5090 単体実測（`v2 16 GB`・`temperature=0.6, top_p=0.95, top_k=20, min_p=0.05`）で Python コード生成が `216.3 → 439.9 tok/s`（**2.03 倍**）、日本語解説が `210.9 → 251.0 tok/s`（**1.19 倍**）へ高速化し、同一 seed 完全再現も確認済みです。
  * **Looped-Qwen4-35B-A3B（`T=1..3`）・v1→v2 1クリック更新・V100/AMD ROCm Qwen4 ソースビルド・DeepSeek Harness 0.6.6 ハング対策**：[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)（MIT、`--loop 2|3`・`--loop-adapter`、[#53](https://github.com/yasakani-dev/yasakani/issues/53) 対応）をエンジン・CLI・ブラウザー UI・DeepSeek Harness に統合し、ブラウザー画面からの v1→v2 1クリック更新を追加しました。Qwen4 エンジン（`yskn_qwen4`）および Gemma 4 / Inkling-2 修正を NVIDIA V100（`sm_70`・CUDA 12.x ソースビルド）と AMD Radeon RDNA 3 / 4（`-DYSKN_HIP=ON`・ROCm 6.4.1 `gfx1100`/`gfx1201` ビルド＆ISA 監査済み、物理 V100 / Radeon / RTX 30・40 は開発者環境で未検証）へ展開しています。あわせて DeepSeek Harness の `"continue"` 後ハング／`Failure reason: terminated` 対策として 15 秒 SSE keepalive・Prefill チャンク間キャンセル（RTX 5090 実測で途中切断から `0.07 秒` で復帰）・リレー切断即破棄（`harness.py` / `quickstart.py` 双方）・`streamIdleTimeoutMs: 900000` を実装しました（`yasakani-harness-0.6.6.zip`）。
* **v0.6.5 の主な更新**：
  * **Qwen4-35B-A3B v2 非対称 MoE エンジン（`yskn_qwen4.dll`）＆ `*-v2.yskn` 共存 4 ティア対応**：層別・行列別の非対称 LNORD MoE（`K_w13 != K_w2`、`W2 >= W13`）と、QSA Indexer 全 10 層（`qsa.idx_qk`）および第 1 層 PLE 射影（`L1.ple.{key,val}_proj`）の無量子化 `BF16` 検証に対応しました。公式 [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI) へ新 4 ファイル **`*-v2.yskn`**（32 GB `17.92 GiB`・24 GB `16.59 GiB`・16 GB `14.59 GiB`・12 GB `10.84 GiB`、非 MoE トランクと出力層は全て `Q8_32`、共有 `.ple4`/`.ple8`・DFlash2 Q8・Vision Q8 は同一）を追加配布します。**既存 v1 の完全温存と互換性**：旧 v1 の 4 ファイル（`*.yskn`）は Hugging Face 上で一切上書きせず残すため、v0.6.2〜v0.6.4 利用者も壊れません。手元の既存 v1 フォルダーは v0.6.5 でも再ダウンロードなしで即起動し、新規導入時は `*-v2.yskn` を取得します（同一フォルダーに v1 と `*-v2.yskn` がある時は自動で v2 を優先します。v2 の 24/16/12 GB 版は **YASAKANI v0.6.5 以降が必須** です）。
  * **Qwen4 カーネル高速化・決定性向上・無劣化ハイブリッド先読み**：1 カーネル融合 `Q8` HC_pre Tensor Core・100% コアレス `Q8` GEMV / LMHead・INT8 TC `M=8` 早期 PDL・`sm_90+` 向け `L2::evict_first` ヒント・16K 超長文脈の 1 パス決定論的 QSA Top-K 圧縮・単一ストリーム統合コミットグラフと無劣化ハイブリッド先読み（`YSKN_Q4_HYBRID_LOOKUP=1`）を追加しました。RTX 5090 単体実測（`.ple4`＋DFlash2 Q8・24K 文脈・貪欲 4 本とも `64/64` 完全一致）では **32 GB**（VRAM `18.96 GiB`・M=1 `275.4` / DF2 平均 `562.5` / 最大 `740.5` / 編集 `1,004.1 tok/s`・20 窓 PPL `4.8089` / KL `0.0216`）・**24 GB**（`17.63 GiB`・`278.0` / `628.8` / `862.4` / `997.9 tok/s`・PPL `4.8235` / KL `0.0550`。同一 `p1_max32` 参照で 33.75 GiB Unsloth `UD-Q4_K_XL` の KL `0.0822` を下回ります）・**16 GB**（`15.63 GiB`・`281.1` / `594.8` / `842.0` / `992.0 tok/s`・PPL `4.8489` / KL `0.1148`）・**12 GB**（`11.88 GiB`・`287.2` / `608.8` / `837.7` / `1,018.9 tok/s`・PPL `5.0089` / KL `0.2618`）を確認しました。3D Pagoda Voxel 一発生成テスト（思考 ON・Chrome WebGL・JS エラー 0・`426.7〜458.9 tok/s`、同条件の 33.75 GiB Unsloth `UD-Q4_K_XL` は `llama.cpp` で `214.3 tok/s`）では、v2 の 24/16/12 GB 版が全て破綻のない五重塔を一発描画しました（v2 32 GB 版も `431.1 tok/s` で完走しましたが、該当 1 回では地形生成直後に `buildMesh(voxels)` を呼ぶ記述順になっていました）。
  * **v2 容量対応 VRAM 計画・v1/v2 共存検出・12/16 GB 向け DFlash2 自動切替（`qwen4_gpu_plan.py`・`cli.py`・`quickstart.py`・`chat.html`）**：新規取得先を `*-v2.yskn` と推奨文脈目安（32 GB `1M`・24 GB `1M`・16 GB `64K`・12 GB `32K`）へ更新し、既存の v1 フォルダーも強制再取得なしでそのまま起動します。空き VRAM が厳しい 12 GB / 16 GB GPU では、`--draft auto` 時に DFlash2（`+0.43 GiB`）を自動オフにして起動します（`--draft on` 指定時は強制有効）。なお `yskn.dll`（0.6.4）・`yskn_inkling2.dll`（0.6.1）・`yasakani-harness-0.6.4.zip` は前版と同一です。
* **v0.6.4 の主な更新**：
  * **ブラウザーからの Qwen4-35B-A3B 1クリック自動ダウンロード・起動・モデル切替（`quickstart/quickstart.py`・`quickstart/chat.html`）**：グレーアウトしていた Qwen4 表示を廃止し、全 4 ティア（32 GB 最高品質・24 GB 高品質・16 GB バランス〈推奨〉・12 GB コンパクト）をセットアップ画面とモデルドロワーから 1 クリックで導入・切替できます。共通サイドカー（トークナイザー・PLE・DFlash2・Vision）は `<保存先>/qwen4_shared/` に 1 回だけ保存し、既存フォルダーからの逆シードとハードリンク（exFAT では自動生成 `yasakani.json` 内の相対パス参照、[#47](https://github.com/yasakani-dev/yasakani/issues/47) 修正）で容量重複をゼロにします。ホスト RAM 22 GiB 未満の PC では自動的に軽量な `.ple4` ＋ `--ple-mode mmap` を選択し、稼働中モデルの自己 VRAM 誤判定修正・VRAM 不足理由の表示・1クリック再スキャン・保存先フォルダー変更・移動平均 MB/s＆SHA-256 検証進捗・切替キャンセルも備えています。
  * **ブラウザー UI・Vision・セキュリティの徹底改善**：Vision 画像表示の CSP（`img-src 'self' data: blob:`）修正・非 Vision モデルでの画像貼付時切替案内・IndexedDB サムネイル永続化・`.webp` 自動変換を実装しました。回答途切れ（`finish_reason="length"`）時の 1 クリック **「続きを生成」** ボタン・ライブ Context メーター・生成中のスクロール引き戻し防止ガード・数式誤判定＆表内パイプ修正・HTML/SVG サンドボックスプレビューも追加しています。さらに削除確認ダイアログ・診断ステータス日英表記・PowerShell / bash 両対応 API スニペット・`403` トークン自動再取得・Agent Playground の停止ボタン・ハーネスリレーの `Host` / `Origin` / `Sec-Fetch-Site` 検証も備えました。
  * **コミュニティ PR 4 本統合 ＆ エンジン／サーバー／CLI バグ修正**：PR [#35](https://github.com/yasakani-dev/yasakani/pull/35)（`@audreyt` 氏：Linux Inkling-2 外部 DFlash2 先読み統合）・PR [#42](https://github.com/yasakani-dev/yasakani/pull/42)（`@yuuna` 氏：NVIDIA RTX Spark / DGX Spark `sm_121` Arm64 Linux・WSL2 対応）・PR [#43](https://github.com/yasakani-dev/yasakani/pull/43)（`@avocadori` 氏：ROCm 7 HIP・RDNA 4 対応）・PR [#46](https://github.com/yasakani-dev/yasakani/pull/46)（`@Albrod` 氏：`serve --parallel --conv-cache-mib`、[#39](https://github.com/yasakani-dev/yasakani/issues/39) 実装）を統合しました。あわせて [#48](https://github.com/yasakani-dev/yasakani/issues/48)（`k_moe_route_256_shgate_pdl` の `__syncthreads()` 2箇所欠落による共有メモリ競合修正・`sm_90+` PTX ガード・スピンバリアの SM 余裕判定＋非バリア経路・`compute_89` PTX 追加・Linux GCC 向け `yskn_q4_ple_mode_t` 修正・全エラー時の `PLE_MMAP` 自動フォールバック）・[#45](https://github.com/yasakani-dev/yasakani/issues/45)（`prepare_wide` と `state_hash` のループ層整合）・[#44](https://github.com/yasakani-dev/yasakani/issues/44)（非対称 2 GPU `TP=2` ランク別 VRAM 計算と `YSKN_DEVICES` 修正）・[#40](https://github.com/yasakani-dev/yasakani/issues/40)（`bench --draft`/`--no-draft` と Qwen4 既定 `temperature=0.0`）を修正しました。`Qwen4Runner` 反復暴走ガード・切断キャンセル・XML ツール空白許容・`step_draft` 巻き戻しと **DeepSeek Harness 0.6.4**（64 MiB 受信・`node` 直接起動・YAML 安全エスケープ）も反映しています。
* **v0.6.3 の主な更新**：
  * **Qwen4-35B-A3B エンジン大幅高速化（`yskn_qwen4.dll`・デコード +17〜+47% ＆ 入力読込 約 3 倍）**：5 段階の CUDA 最適化を 3 世代ビルド（`sm_86 / sm_89 / sm_120a`）へ統合しました（既存 `0.6.2` の `.yskn` モデルは再取得不要・64/64 貪欲出力一致）。RTX 5090 1 枚単体の DFlash2 Q8 平均は 12 GB 版 **833.5 tok/s**（最大 **1,208.5 tok/s**）・16 GB 推奨版 **779.7 tok/s**（最大 **1,044.6 tok/s**）・24 GB 版 **700.4 tok/s**（最大 **887.5 tok/s**）・32 GB 最高品質版 **611.7 tok/s**（最大 **826.3 tok/s**、平均 +38.6%・最大 +46.6%）へ向上し、4K/16K 入力読込も **2.9〜3.0 倍**（`10.3K〜12.3K tok/s`）に速くなりました。
  * **エンジン・サーバー・CLI・Quickstart・DeepSeek Harness 0.6.3 の一括バグ修正**：16 GB RAM 環境向け `--ple-mode mmap` の C ABI 実装・Qwen4 先読み（DFlash2）の通常チャット／`bench`／思考中での既定有効化・16 GB GPU の VRAM 計画と 64K 文脈ティア修正・Vision 自動解放・`TokenMaskCache` 衝突修正・Gemma 4 ツール呼び出し構文＆思考／終了トークン修正を行いました。さらに並列実行の画像キャンセル時デッドロック解消・日本語 Windows での `--loop` 起動＆32 GB VRAM 計画修正・HTTP/1.1 `chunked`＆64 MiB 受信対応・CLI 位置引数と `SHA256SUMS.txt` 照合対応・Linux `build/bin/libyskn.so` 自動検出・**DeepSeek Harness 0.6.3**（Qwen4 対応・Node 未導入 PC での `npm ci` 修正・外部レジストリ通信遮断・`web_search` 除外・Windows サンドボックス対応・思考の自動展開表示）をまとめて修正しています。
* **v0.6.2 の主な更新**：
  * **Qwen4-35B-A3B 即日対応（`yskn_qwen4.dll`・RTX 30 / 40 / 50 マルチアーキテクチャ）**：専用の CUDA エンジン（`sm_86 / sm_89 / sm_120a`）と `.yskn` 統一拡張子（`YQK4` マジック判別・`.yq4` 後方互換）を追加しました。配布モデル（[yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI)）は最高品質（32 GB・`17.89 GiB`）・高品質（24 GB・`16.44 GiB`）・品質〈推奨〉（16 GB・`12.64 GiB`）・軽量・最速（12 GB・`8.72 GiB`）の 4 プロファイルを用意します。第 1 層 PLE 表をホスト RAM 側へ逃がして VRAM を 0 GiB に抑え（`qwen4.ple4` `9.84 GiB` / `qwen4.ple8` `19.07 GiB` / NVMe mmap）、4-bit RotG4 KV（`5,760 B/tok`）で 24 GB 帯 1M・16 GB 帯 256K 文脈に収めます。静止画用 Vision（`qwen4_vision_q8.yskn`・ディスク `0.45 GiB` / 稼働時 `0.59 GiB`）は画像入力時だけ読み込むため待機時は 0 GB です。RTX 5090 1 枚単体の実測で `q4_dflash2_q8.yskn`（`0.43 GiB`）併用時に最大 **952 tok/s**、20 区間品質検証を通過しています（RTX 30・40 実機は開発者環境で未検証）。
  * **ブラウザー UI の黒白モノクロ刷新（`quickstart/chat.html`）**：白黒基調の画面へ整理し、Qwen4 4 プロファイルとホスト RAM 自動計画を載せました（既存の 6 モデルはそのまま使えます）。
* **v0.6.1 の主な更新**：
  * **AMD Radeon RDNA 3 / RDNA 4 本体 HIP ランタイム統合（`-DYSKN_HIP=ON`）**：v0.6.0 の単体カーネル基盤から進め、NVIDIA CUDA なしで ROCm Clang/HIP から完全なエンジン本体 **`libyskn.so`** をビルドできます。**RX 7900 XTX (`gfx1100`)・RX 9070 XT / Radeon AI PRO R9700 32 GB (`gfx1201`)** 等に対応します（AMD 公式 `matrix_calculator.py` 検証済み `v_wmma_f32_16x16x16_f16` / `v_dot4_i32_iu8`・`rocm-smi` 自動 VRAM 計画・`build_hip/bin/libyskn.so` 自動検出。開発者は ROCm 6.4.1 ビルド・ISA・シンボル監査済み、Radeon 実機は未検証）。
  * **物理 2× V100 / 2 枚 GPU `TP=2` 修正＆65 トークン以上の同期バグ修正（[#41](https://github.com/yasakani-dev/yasakani/pull/41)）**：`@kinoyu-ai` さんによる PR [#41](https://github.com/yasakani-dev/yasakani/pull/41)（物理 2× Tesla V100-SXM2-16GB 実機でのクロスデバイス CUDA Event・Volta RotG4 の `M=1..64` ビット完全一致・2 枚 `TP=2` の GPU 隔離／VRAM 計画・`widecheck` 判定修正）を取り込み、さらに R9700 実機報告で見つかった `src/q35_g6_volta.cuh` の `M >= 65` 同期抜け（`__syncthreads()` 1 行不足）を修正しました。
  * **異種 GPU などの `TP=2` 非 P2P ホスト経由を高速化（CPU 加算・同期をゼロ化）**：Qwen3.8-27B と Inkling-2 Mini の両系統で、非 P2P ホストフォールバック時のシングルスレッド CPU 加算と毎層 CPU 同期（1 ステップ約 390 回）を撤廃。デコードは Zero-Copy Mapped ホストメモリ、Prefill は 8 分割全二重パイプライン DMA＋GPU 側 IEEE-754 加算へ刷新しました（既定 FP32 で 0-ULP 完全一致、RTX 5090 強制ホスト比較で 32K Prefill `2,265 → 2,723 tok/s`・任意 `YSKN_TP_HOST_BF16=1` で **`3,603 tok/s`（+59%）**・`selfcheck` 全項目合格）。
  * **Inkling-2 Mini の `tools` 500 修正＆コミュニティ整備**：`server.py` のプレフィックスキャッシュ記録時に 3 要素タプルを 2 要素展開していた不具合を修正し、非ストリーム／ストリーム双方で HTTP 200 を確認しました。あわせて `--loop 2|3` の自動文脈 VRAM 見積り・実機報告／不具合 Issue テンプレート・`CONTRIBUTING.md` 更新・[GitHub Discussions](https://github.com/yasakani-dev/yasakani/discussions) 導線を追加しています。
* **v0.6.0 の主な更新**：
  * **初回入力読込（Prefill）の大幅高速化（RTX 30・40・50 全般）**：**Qwen3.8-27B** は 16-warp ゼロ再読込 GEMM・WY Chunkwise-64 GDN・4-bit RotG4 KV 上の BF16／一時 FP8 FlashAttention-2 により、RTX 5090 実測で入力読込が **最大 1.43 倍**（64K：`18.6 秒 → 13.0 秒`、8K 純粋読込：`5,311 → 6,965 tok/s`・32/32 出力一致・通常生成の速度低下なし）になりました。**Inkling-2 Mini** も BF16 TC 最適化と RTX 50 向け NVFP4 読込で **2.04〜2.39 倍**（2K：`3,526 tok/s`、2-plane 設定時は最大 `4,930 tok/s`・`3.32 倍`）へ高速化しました（[詳細](#060-で変わったこと) · [Prefill 実測表](docs/MEASUREMENTS.ja.md#入力読込prefill速度と初回応答時間ttft)）。
  * **2 枚 GPU 並列（`TP=2`・`YSKN_DEVICES=0,1`）対応**：**Qwen3.8-27B** と **Inkling-2 Mini** の両方で、2 枚の GPU に重みと KV キャッシュをちょうど **50% ずつ分割** して 1 つのモデルを動かせます（Qwen3.8 は `int64` 厳密加算 AllReduce で `M <= 64` のロジット差 `0.00e+00`・`selfcheck` 合格、Inkling-2 も全 5 モードでトークン 100% 一致。RTX 5090 での同一 GPU／P2P／Host 経路検証済み、物理 2 枚実機は未検証）。
  * **NVIDIA V100（`sm_70`・Volta）ネイティブ対応＆AMD Radeon RDNA 3 / 4 実験用 HIP カーネル基盤**：Qwen3.8-27B・Inkling-2 Mini の両系統に V100 専用 `HMMA.884`／`IDP.4A` 経路を実装しました（CUDA 12.x ソースビルド対応。CUDA 12.8 実 `sm_70` SASS で全カーネル 0 B スピル確認＋RTX 5090 での仮想 1×V100・仮想 2×V100 `262K` `selfcheck` 合格、V100 実機は未検証）。あわせて **AMD RX 7900 XTX（`gfx1100`）・RX 9070 XT（`gfx1201`）向け実験用 HIP コア計算カーネル群**（`src/gpu_compat.hpp`・`src/hip/`、ROCm 6.4.1 `hipcc` で 40/40 Wave32 カーネル 0 B スピル確認＋共通ソース数値検証合格、フルランタイム統合は次段）を先行公開します。
* **v0.5.2 の主な更新**：脱・黒画面の完全ブラウザー GUI とゼロテレメトリ DeepSeek Harness 統合（`START.cmd` / `./START.sh`）を追加しました。あわせて構造化出力（`response_format`・`tool_choice: "required"`）・ストップ厳密打ち切り・16 GB 安全マージン（[#37](https://github.com/yasakani-dev/yasakani/issues/37)）・Prometheus `/metrics` に対応しています（[詳細](#052-で変わったこと)）。
* **v0.5.0 の主な更新**：全 3 モデル系統（**Qwen3.8-27B**・**Gemma 4 31B**・**Inkling-2 Mini**）の KV キャッシュを、キャリブレーション不要の 4-bit **RotG4** へ一本化しました（[詳細](#050-で変わったこと)）。
* **v0.4.4 の主な更新**：**Looped Qwen3.8-27B（LOOPthinkingモード `T=2 / T=3`）** を `yskn.dll` とブラウザー画面へ統合しました（[詳細](#044-で変わったこと)）。
* **v0.4.0〜v0.4.3 の主な更新**：**Gemma 4 31B Dense** 試験対応（[0.4.3](#043-で変わったこと)）やブラウザー UI 強化（[0.4.2](#042-で変わったこと)）、12 GB 帯向け軽量モデル 8.42 GB（[0.4.1](#041-で変わったこと)）のほか、多段ブランチ先読みツリー・2〜64行ビット完全一致・パターン置換再利用（[0.4.0](#040-で変わったこと)）を備えています。

**[Windows 版をダウンロード（v0.7.2）](https://github.com/yasakani-dev/yasakani/releases/download/v0.7.2/yasakani-quickstart-0.7.2.zip)** · [配布ファイルと SHA-256](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.2) · [雑談・質問（Discussions）](https://github.com/yasakani-dev/yasakani/discussions) · [8エンジンとの速度比較](docs/MEASUREMENTS.ja.md#思考なしreadme-と同じ表反復等を除いた平均toks) · [量子化方式と変換ツール（Apache-2.0）](tools/convert/README.md) · [コード編集の実演動画](https://github.com/yasakani-dev/yasakani/releases/download/v0.7.2/fast_live_uncut.mp4)

<a name="2-つのモデル"></a>
<a name="必要なもの"></a>
<a name="限界"></a>

## モデルと対応環境

![RTX 5090 1枚・1件ずつ・思考なし・--max-ctx 32768・3回中央値（v0.4.0〜0.4.2 同一エンジン・入力読込を除く）。最高品質モデル（15.72 GB）399 / 2,036 tok/s・品質モデル（12.37 GB）432 / 2,074 tok/s・最速モデル（10.31 GB）494 / 2,096 tok/s・軽量モデル（8.42 GB）521 / 2,116 tok/s。](docs/assets/hero-ja.svg)

上の速度は RTX 5090 1枚・1件ずつ・思考なし・`--max-ctx 32768`・3回中央値（入力読込を除く生成 tok/s）です。JSONL 編集は 60 行のうち 1 行だけ直して全行を返す自作課題で、未変更部分の広い写し確認（1回最大64トークン）が効くため高速になります。他の GPU では遅くなり、速さと動作は保証しません。

### 選べる6つのモデル

| 番号 | モデル | 本体容量 | 目安 VRAM | 特徴・配布先 |
|---:|---|---:|---|---|
| **1** | **品質モデル［推奨］** | 12.37 GB | 24 GB〜 | 普段使いの推奨。精度と速度のバランスが最も良い標準構成（[Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-quality)） |
| **2** | **最速モデル** | 10.31 GB | 16 GB〜 | 16 GB 以上のカードで高速に動く Qwen3.8-27B（[Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-speed)） |
| **3** | **最高品質モデル** | 15.72 GB | 24 GB〜 | 各部を品質モデルより 1 bit 多く保持し元の BF16 に最も近い構成（[詳細](#max-quality-model) · [Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-max-quality)） |
| **4** | **軽量モデル** | 8.42 GB | 12 GB〜 | 2/3/4 bit 混合圧縮で 12 GB カードに対応する構成（[詳細](#041-で変わったこと) · [Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-light)） |
| **5** | **Inkling-2 Mini〈試験的〉** | 15.05 GB | 24 GB〜 | Thinking Machines Lab の MoE モデル。文章と静止画に対応・1件ずつ（[詳細](#inkling-2-mini) · [Hugging Face](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)） |
| **6** | **Gemma 4 31B〈試験的〉** | 12.64 GB | 24 GB〜 | Google の 31B Dense モデル（3-bit＋補助ドラフター 1.65 GB・Apache-2.0）。文章・1件ずつ（[詳細](#gemma-4-31b) · [Hugging Face](https://huggingface.co/yasakani-dev/Gemma-4-31B-YASAKANI-3bit)） |

### GPU ごとの目安

| お使いの GPU | 選べるモデル | Windows での動作確認 |
|---|---|---|
| RTX 5090（32 GB） | 全6モデル（品質・最速・最高品質・軽量・Inkling-2 Mini・Gemma 4 31B） | 開発者が実機で検証済み |
| RTX 3090・3090 Ti・4090（24 GB） | 全6モデル（0.5.0 の RotG4 で Qwen3.8 品質はフル `262K`・Gemma 4 はフル `65K`・最高品質は最大 `212K`。利用者報告は [#24](https://github.com/yasakani-dev/yasakani/issues/24)・[#29](https://github.com/yasakani-dev/yasakani/issues/29)） | 対応ビルドあり。開発者は未検証・最適化なし |
| 対象の RTX 40・50 シリーズ（16 GB） | 最速・軽量（0.5.0 の RotG4 で自動文脈は最大 `65K`〔`shead` 有〕〜`98K`〔`shead` 無〕） | 対応ビルドあり。開発者は未検証・最適化なし |
| 対象の RTX 30・40・50 シリーズ（12 GB） | 軽量（8.42 GB。0.5.0 の RotG4 で自動文脈は最大 `49K`・空き 11.7 GiB 以上推奨） | 対応ビルドあり。12 GB 実機は未検証（RTX 5090 での制限検証のみ） |
| NVIDIA V100 16 GB / 32 GB（`sm_70`・Volta、単体または 2 枚 `TP=2`） | Qwen3.8-27B・Inkling-2 Mini（CUDA 12.x ソースビルド対応。2 枚刺し `YSKN_DEVICES=0,1` で VRAM を 50/50 分割） | 寄稿者（`@kinoyu-ai`、PR [#41](https://github.com/yasakani-dev/yasakani/pull/41)）が物理 2× V100-SXM2-16GB 実機で検証済み。開発者は CUDA 12.8 `sm_70` SASS・RTX 5090 仮想 `YSKN_VOLTA_PATH=1` で検証 |
| AMD Radeon RDNA 3 / 4（`gfx1100` RX 7900 XTX、`gfx1201` RX 9070 XT / Radeon AI PRO R9700 32 GB） | エンジン本体 `libyskn.so`（Linux ROCm `-DYSKN_HIP=ON` ソースビルド＋`rocm-smi` 自動 VRAM 計画） | ROCm 6.4.1 本体ビルド・95 C ABI シンボル・`v_wmma`/`v_dot4` ISA・0 B スピル監査済み（開発者は Radeon 実機未検証） |

* **広い写しの自動確認（0.1.7〜）**：RTX 30・40・50 シリーズでは初回起動時にカード上で 16 トークン計算とのビット完全一致と速度を確認し、速くなる幅だけを有効化します（利用者報告：RTX 4090 で編集 1.85〜1.99 倍・RTX 3090 / 3090 Ti で 1.52〜1.61 倍・RTX 5060 Ti で 64 幅有効。[#24](https://github.com/yasakani-dev/yasakani/issues/24) · [仕組み](docs/FAQ.ja.md#wide-copy-passes-per-gpu)）。
* **入力の高速読み込み（0.2.0 / 0.3.4 / 0.6.0〜）**：VRAM 30,000 MiB 以上のカードでは新しい入力読込を既定で使います。22,000〜30,000 MiB のカードでも `--max-ctx` 指定時に 1,800 MiB 以上の空きが残れば自動で有効になります（[#24](https://github.com/yasakani-dev/yasakani/issues/24)・[#34](https://github.com/yasakani-dev/yasakani/pull/34) · [小さいカードでの設定](docs/FAQ.ja.md#prompt-reading-smaller-cards)）。0.6.0 では RTX 30・40・50 共通の入力読込カーネルを全面高速化しました（さらに RTX 40/50 は一時 FP8 注意スクラッチ、RTX 50 は Inkling-2 の NVFP4 読込も効きます）。
* **複数 GPU（`TP=2`）・V100・Linux・AMD HIP**：1 枚だけ選ぶ時は `--device N`（[#20](https://github.com/yasakani-dev/yasakani/issues/20)）、2 枚で 1 つのモデルを動かす時は `YSKN_DEVICES=0,1`（Qwen3.8-27B・Inkling-2 Mini の重みと KV を 50/50 分割）を使います。Linux・V100（CUDA 12.x）はソースビルド手順があり、AMD RDNA 3/4 向け実験用 HIP コアカーネル基盤は `src/hip/` にあります（Intel GPU と Mac は非対応）。[対象 GPU と要件](docs/FAQ.ja.md#どの-gpuどの-os-で動く) · [ソースビルド手順（Linux / V100 / HIP）](BUILDING.md#linux-building-from-source)

<a name="使いはじめ"></a>

## 使いはじめ

Windows 11（64 ビット）・Python 3.10 以上・NVIDIA ドライバー 580 以上・Visual C++ 2015–2022 ランタイム（x64）・ディスク空き容量約 20 GB を用意します。

1. `yasakani-quickstart-0.7.2.zip` を `C:\yasakani` のような英数字だけのフォルダーに展開します（Linux はクローン後に `./START.sh` を実行）。
2. **`START.cmd`** をダブルクリックします（Linux は `./START.sh`）。すぐにブラウザーのセットアップ画面が開き、GPU の自動診断・6 モデルの視覚選択・ダウンロード進捗・点検バッジまでコマンド入力なしで完結します（従来のコンソールメニューを出す時は `START.cmd --menu`）。
3. 2 回目以降は `START.cmd` を開くだけでブラウザー画面（`127.0.0.1` のみで動作）が直接立ち上がります。

### ブラウザー画面の4つのタブ（0.5.2 で全面刷新・DeepSeek Harness 統合）

* **チャット（`#chat`）**：開閉式サイドバー（全文検索・ピン留め・名前変更・フォルダ／タグ・JSON/JSONL/Markdown 入出力）と編集・再生成時の**会話ブランチ分岐（`< 1/2 >`）**を備えます。外部 CDN ゼロのコードハイライト・Dark/Light/High-Contrast テーマ切替・JSON Schema 設定 UI・コード／テキスト／静止画添付にも対応しています。Qwen3.8 系モデルでは **LOOPthinkingモード（`T=1` 標準 64L / `T=2` 80L / `T=3` 96L）** を上部バーから 1 クリックで切り替えられ、初回のみ MIT アダプター（約 251 MB）を自動取得・検証します。
* **診断・計測（`#diag`）**：ライブ VRAM メーター＆推移スパークライン・先読み受容率リング・平均 τ・キャッシュヒット率を表示します。ワンクリック環境診断・通常生成＆編集コピー（JSONL 書き換え）スピード測定・ライブ `/metrics` ビューアも備えています。
* **エージェント & API（`#agent`）**：稼働中のローカルサーバーをそのまま使う **DeepSeek Harness 1 クリック起動**（追加 VRAM ゼロ、テレメトリ・フィードバック・ログ送信・アカウント連携など 18 個の外部送信プラグインを起動時に完全停止）、ツール呼び出しプレイグラウンド、Cursor / Cline / Roo Code・VS Code Continue・Claude Code・Python・`curl` 設定スニペットをまとめて使えます。
* **セットアップ（`#setup`）＆モデルドロワー**：GPU・ドライバー・空き容量診断とダウンロード済みモデルの切り替えを行えます。対応する未取得モデルの **「取得して切り替える」** や更新確認もブラウザー内で完結できます。

ターミナルのチャットでは `/effort medium` で思考量を抑え、`/think off` で思考を切れます。[手動インストール](python/README.md#install) · [API の詳細](python/README.md#the-server)

**自動更新（0.1.7〜）**：起動時に1時間に1回まで GitHub の最新版を確認し、新しい版があれば画面に **「更新する」** ボタンを出します（押すまで何も書き換えません。「モデル・状態」タブの **「更新を確認」** や `START.cmd --action update` で即時確認、`START.cmd --action rollback` で1つ前の版へ復元、`--no-update-check` で自動確認停止）。モデルは残したままエンジンとパッケージだけを更新します。[更新の仕組み](docs/FAQ.ja.md#更新はどう動く)

<a name="速さ"></a>

## 速度と品質

<a name="060-で変わったこと"></a>

**0.6.0 で変わったこと**（RTX 30/40/50 全般の入力読込高速化、2 枚 GPU 並列 `TP=2`、NVIDIA V100 `sm_70` ネイティブ対応、AMD RDNA 3/4 実験用 HIP カーネル基盤）

* **初回入力読込（Prefill）の大幅高速化（通常生成の速度低下なし・モデル再取得不要）**：
  * **Qwen3.8-27B（`yskn.dll`）**：16-warp ゼロ再読込 GEMM（`src/q35_g6_fast.cuh`）・WY Chunkwise-64 TF32 GDN（`src/q35_gdn_chunk.cuh`）・4-bit RotG4 KV キャッシュ上の FlashAttention-2（`src/q35_atx_rotg4_fa2.cuh`、RTX 30 以降は BF16、RTX 40/50 は KV 本体 4-bit のまま計算時だけ一時 FP8 化）を追加しました。RTX 5090 実測（品質 27B）で純粋読込が `2K: 4,722 → 5,841 tok/s`（`1.24 倍`）・`8K: 5,311 → 6,965 tok/s`（`1.31 倍`）・`32K: 4,531 → 6,153 tok/s`（`1.36 倍`）・`64K: 3,787 → 5,251 tok/s`（`1.39 倍`）に向上し、先読み込みの通し入力読込は **1.31〜1.43 倍**（`64K: 18.58 秒 → 12.99 秒`・貪欲 32/32 完全一致）です。
  * **Inkling-2 Mini（`yskn_inkling2.dll`）**：広い自動バッチ（`max_rows` 最大 `1024`）・RTX 30/40/50 共通の BF16 Tensor Core 読込 GEMM と FlashAttention（`ink2_packed_prefill.cuh`・`ink2_flash_tc.cuh`）・RTX 50 向け NVFP4 MoE 読込（`ink2_nvfp4.cu`）を統合しました。RTX 5090 実測で既定 **2.04〜2.39 倍**（`2K: 1,509 → 3,526 tok/s`、`32K: 22.1 秒 → 10.8 秒`、2K/8K/32K 貪欲 32/32 一致）、`YASAKANI_INK2_NVFP4_PLANES=2` 指定時は最大 **3.32 倍**（`4,930 tok/s`）です。
* **2 枚 GPU 並列（`TP=2`・`YSKN_DEVICES=0,1`）**：
  * **Qwen3.8-27B（`src/q35_tp.hpp`・`src/q35_tp.cu`・`yskn_open_tp`）**：2 枚の GPU へ重みと 4-bit RotG4 KV キャッシュを **50.0% ずつ厳密分割**（`LNORD 7.87 GB → 3.93 + 3.93 GB`、`RotG4 KV 208 → 104 + 104 MiB`）し、`int64` 厳密加算 AllReduce と `tp2_sync_amax`（P2P 優先・Host 自動フォールバック）で統合します。RTX 5090（`YSKN_DEVICES=0,0`・P2P／Host 両経路）で `M <= 64` ロジット差 **`0.00e+00`** 完全一致・`spec_generate64` `49/49` 一致・`yasakani selfcheck` 合格を確認しました。
  * **Inkling-2 Mini（`src/inkling2/ink2_engine.cpp`・`ink2_tp_info`）**：重みと KV キャッシュを **50.0% ずつ分割**（`18.90 GB → 10.36 + 10.36 GB`、KV `751.3 → 375.7 MiB`／GPU）。RTX 5090 の全 5 モード検証（`tp1`・`volta_tp1`・`tp2_samegpu`・`tp2_hostfallback`・`volta_tp2`）でトークン 100% 一致を確認しました。
* **NVIDIA V100（`sm_70`・Volta）ネイティブ対応（CUDA 12.x ソースビルド）**：
  * **Qwen3.8-27B**（`src/lnord_volta.cuh`・`src/q35_g6_volta.cuh`・`src/q35_atx_rotg4_volta.cuh`）と **Inkling-2 Mini**（`src/inkling2/ink2_volta.cuh`）の両方に、`sm_70` 専用 FP16 WMMA（`HMMA.884`）・`IDP.4A` DP4A・`volta_compat.cuh` 経路と仮想テスト用フラグ `YSKN_VOLTA_PATH=1` を追加しました。CUDA 13 が `sm_70` を廃止しているため、配布版 Windows DLL は `sm_86 / sm_89 / sm_120` 向けとし、V100 は CUDA 12.x でソースビルドして利用します（[BUILDING.md](BUILDING.md#gpus)）。
  * CUDA 12.8 の実 `sm_70` ビルドで全カーネル 0 B スピル（Qwen3.8：73/73 カーネル 0 B・`15,808 HMMA.884`・`5,120 IDP.4A`、Inkling-2：17/17 カーネル 0 B・`1,792 HMMA.884`）を確認し、RTX 5090 上の仮想 1×V100・仮想 2×V100 とも `262,144` 文脈 `selfcheck` 合格を確認しました（V100 実機は未検証）。
* **AMD Radeon RDNA 3（`gfx1100`）・RDNA 4（`gfx1201`）実験用 HIP カーネル基盤（`src/gpu_compat.hpp`・`src/hip/`）**：
  * 共通 GPU 抽象化ヘッダーと Wave32 向けコア計算カーネル群（`LNORD` WMMA/DP4A・`G6` 融合 GEMM・`RotG4` デコード／FA2・`int64` 厳密 `TP=2` AllReduce・Inkling-2 DP4A、`src/hip/build_hip.sh`）を先行公開します。ROCm 6.4.1 `hipcc` で RX 7900 XTX（`gfx1100`）・RX 9070 XT（`gfx1201`）双方の 40/40 Wave32 カーネル 0 B スクラッチスピル（LDS 最大 53.5 KB、`v_wmma_f32_16x16x16_f16`・`v_dot4_i32_iu8` 出力）を確認し、RTX 5090 での共通ソース数値等価検証にも合格しました。`engine35` 本体ランタイムのフル HIP 統合は次段予定、Radeon 実機は未検証です。

<a name="052-で変わったこと"></a>

**0.5.2 で変わったこと**（脱・黒画面の完全ブラウザー GUI、ゼロテレメトリ DeepSeek Harness 統合、構造化出力、Linux 起動対応）

* **完全ブラウザー GUI＆ゼロテレメトリ DeepSeek Harness 統合（`quickstart/chat.html`・`quickstart/quickstart.py`）**：初回起動から黒いコンソールでの手入力をなくしました。ブラウザーのセットアップウィザード（`#setup`）で GPU／ドライバー／空き容量診断・VRAM 適合バッジ付き 6 モデル視覚選択・中断再開つきのリアルタイムダウンロード進捗・点検バッジまで完結できます。チャット画面も左サイドバー（全文検索・ピン留め・リネーム・フォルダ／タグ・JSON/JSONL/Markdown 入出力）と**会話ブランチ分岐（`< 1/2 >`）**へ刷新しました。外部 CDN ゼロのコードハイライト・Dark / Light / High-Contrast 手動テーマ切替・プロンプトプリセット・JSON Schema 設定 UI・**診断・ライブテレメトリ（`#diag`）**・**エージェント＆API（`#agent`）**も統合しています。さらにエージェントタブから **DeepSeek Harness** を 1 クリック起動でき、OTel テレメトリ・利用状況解析・評価ボタン・セッションログ送信・アカウント連携・DeepSeek クラウド検索／API を含む **18 プラグインの無効化＋環境変数レベルのテレメトリ無効化** により外部送信を完全に遮断します（稼働中サーバー共有で追加 VRAM ゼロ、YASAKANI 終了時に自動停止）。Qwen3.8 の反復推論は **LOOPthinkingモード（`T=1〜3`）** へ表記を統一しました。`START_FILES` 互換を維持しているため v0.5.0 からのブラウザー 1 クリック自動更新もそのまま動きます。
* **構造化出力（`response_format`）＆ `tool_choice: "required"` の厳密強制**：Qwen3.8・Gemma 4 の両方で `response_format`（`json_object` / `json_schema`）と必須ツール呼び出しをトークンレベルで強制します（通常チャット時は従来通りオーバーヘッドゼロ）。あわせてストップ文字列の厳密早期打ち切り（`completion_tokens` 整合）に対応しました。
* **Linux 起動スクリプト・16 GB 安全マージン・Prometheus `/metrics`・CI**：リポジトリルートに `./START.sh` を追加し `quickstart.py` を Linux 対応化、Linux 16 GB GPU 向けの安全マージン（`LINUX_EXTRA_MARGIN_MIB = 512`・[#37](https://github.com/yasakani-dev/yasakani/issues/37)）、`GET /metrics`（Prometheus 形式）と会話プレフィックスキャッシュ統計、GitHub Actions CI（`tools/ci/github-actions-ci.yml`）、および [Prefill / TTFT 実測表](docs/MEASUREMENTS.ja.md#入力読込prefill速度と初回応答時間ttft) を追加しました（`yskn.dll` は v0.5.0 と同一です）。

<a name="050-で変わったこと"></a>

**0.5.0 で変わったこと**（全 3 モデル系統を 4-bit **RotG4** KV キャッシュへ一本化・モデル再取得不要）

* **全モデルの KV キャッシュを 4-bit `RotG4` に統一**：Qwen3.8 の KV8／KV5・Gemma 4 の global BF16・Windows 版 Inkling-2 の 8-bit MXFP8・Linux 版 Inkling-2 の global BF16 を廃止し、キャリブレーション不要の 4-bit **RotG4**（Rotated Gaussian 4-Bit：Walsh-Hadamard 直交回転＋固定 4-bit Lloyd-Max 表＋ヘッド単位 FP16 スケール。先頭シンクと直近局所窓は高精度のまま保持）へ一本化しました。取得済みの `.yskn` モデルフォルダーは一切変更せずそのまま動きます（旧 `kvq_u5.bin` は不要となり無視されます）。
* **大幅な VRAM 削減と全 GPU 帯の自動文脈拡張**：
  * **Qwen3.8-27B（エンジン `17,408 B/tok`・自動見積 `18,000 B/tok`、旧 KV8 は `36,000 B/tok`）**：フル 262,144 トークンの KV 使用量が **`8,320 MiB → 4,430 MiB`**（`-46.8%`）へ半減しました。24 GB カード（画面 1 GB 使用時）では品質モデルが `180K → フル 262,144`、最高品質モデルが `98K → 212,992` へ拡大します。16 GB カードの最速モデルは `65,536`（`shead` あり）〜`98,304`（なし）、12 GB カードの軽量モデルは最大 `49,152` です。32 GB カードでは `--yarn2` が品質・最高品質ともフル **`524,288`** に広がり、`--parallel 4` も `131K〜147K`（`--parallel 2` はフル `262,144`）へ伸びます。RTX 5090（Windows 11）で品質・軽量 `selfcheck`（3 課題＋2,206 位置 64 対 16 ビット一致）・`--parallel 4` `selfcheck`・`--loop 3` 7 項目一致と SSE（`316.0 tok/s`）を全て確認しました。品質モデルの `16K / 64K / 128K` VRAM は `19,824 / 20,672 / 21,779 MiB`、長文先読みは `440.1 / 440.9 / 439.7 tok/s`（`plain == spec` 100% 一致）です。
  * **Gemma 4 31B（`22,016 B/tok`、旧 global BF16 は `81,920 B/tok`）**：フル 65,536 トークンの KV 容量が **`3.20 GB`** へ縮小し、32 GB に加えて 24 GB カードでもフル **`65,536`** トークンが自動で選べます。RTX 5090 で `selfcheck`（3 課題＋2,207 位置ビット一致）・1,400 トークン超の `RotG4` 区間 `f16 == f64` ビット一致（BF16 比 Top-1 `100.0%`・平均 `|dNLL| 0.00085`）・`16K / 64K` VRAM `19,642 / 20,666 MiB`（`+48K` 増分 `+1,024 MiB`・`415.2 / 424.9 tok/s`）を確認しました。
  * **Inkling-2 Mini（`RotG4-128`, `9,216 B/pos` KV・ドラフター込み `19,456 B/pos`）**：Windows 版 `yskn_inkling2.dll` の 8-bit MXFP8 と Linux 版 `libyskn.so`（`-DYSKN_WITH_INK2=ON`）の global BF16 を置き換えました。RTX 5090 で `ink2_selftest` 0/42 件失敗、`--fast off` 標準道 `selfcheck` 3/3 合格、`16K / 32K` VRAM `20,144 / 20,440 MiB`（`+16K` 増分 `+296 MiB`・入力読込 `1,511.9 tok/s`・生成 `328.5 / 324.5 tok/s`）・静止画入力の維持を確認しました。

<a name="044-で変わったこと"></a>

**0.4.4 で変わったこと**（Looped Qwen3.8-27B LOOPthinkingモード 1 クリック対応・量子化と変換導線の整理）

* **Looped Qwen3.8-27B（LOOPthinkingモード `T=2 / T=3`）を `yskn.dll` とブラウザー画面へ統合**：[jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)（MIT ライセンス・アダプター約 251 MB）の反復中間層と `</think>` 連動の思考区間限定 LoopCD-Hidden（既定 `T=3` で `ω=0.15`）を CUDA エンジンへ組み込みました。Qwen3.8 全 4 モデル（品質・最速・最高品質・軽量）で、ブラウザー画面から **1 クリック**（初回自動ダウンロード・SHA-256 検証・設定保存）、または `START.cmd --loop 2|3`／`yasakani serve --loop 3` で利用できます（既定 `T=1` の動作と出力は従来と完全一致、`--parallel 2` 以上とは併用不可）。
* **AIME 2025 全 30 問での実測（RTX 5090 1 枚・`temperature=1.0, top_p=0.95, top_k=20, max_new=16384`・問題ごと同一乱数条件 1 回・補助ドラフター有効）**：
  * **品質モデル（12.37 GB）**：標準 `T=1` の **20/30（66.7%、702.8 秒）** から、`T=2` で **21/30（70.0%、651.9 秒・思考トークン `-19.1%`）** へ伸びました。`T=3`（LoopCD `ω=0.15`）では **23/30（76.7%、+10.0 pt、上限内で完了した 23 問は全て正解）** となり、標準 `T=1` の最高品質モデル（21/30）を上回りました。共通正解 19 問の思考量は `-33.3%` で、先読み受理数も `4.96 → 6.13 tok/pass` へ上がり、共通正解の経過時間は `T=1` と同等（`1.01×`）でした。
  * **最高品質モデル（15.72 GB）**：標準 `T=1` の **21/30（70.0%）** から、`T=2`・`T=3` とも **22/30（73.3%、思考トークン `-13.1%` / `-11.6%`）** へ向上しました。
* **量子化方式と変換ツール（Apache-2.0）の導線整理**：`README.ja.md`・`README.md`・`tools/convert/README.md`・`docs/FAQ*.md` を整理し、Qwen3.8・Gemma 4 31B（`gemma4_convert.py`）・Inkling-2 Mini の全 3 変換器と量子化方式（Qwen3.8・Gemma 4 は 2〜5 bit トレリス量子化専用・FP8 非対応）を先頭からたどれるようにしました。

<a name="043-で変わったこと"></a>

**0.4.3 で変わったこと**（Gemma 4 31B Dense 試験対応・Linux Inkling-2 先読みツリー刷新）

* **Gemma 4 31B Dense（3-bit＋補助ドラフター）に対応**：`google/gemma-4-31B-it`（Apache-2.0）を 3-bit 圧縮（12.64 GB）＋補助ドラフター（1.65 GB、出力層は本体を共有して 1.62 GB 節約）で `yskn.dll` に統合しました。RTX 5090（`--max-ctx 32768`・貪欲法）で `yasakani bench` 4 課題平均 **286.2 tok/s**（`explain 287.5 / code 321.8 / story 197.0 / proof 338.4 tok/s`）、VRAM 使用量は約 `20.9 GB`、`yasakani selfcheck`（3 課題＋最大 64 行の広い写し 2,207 位置ビット完全一致）に合格しています。`START.cmd` の選択肢 6（`--model gemma4`）、ブラウザー画面の未取得モデル1クリック取得、公開用エージェント（`yasakani-harness-0.4.3.zip`）から利用できます（24 GB 以上のカード向け、実機検証は RTX 5090 のみ）。
* **Qwen3.8-27B の完全互換を維持**：新 `yskn.dll`（3 世代 `sm_86 / sm_89 / sm_120` ビルド）でも Qwen3.8-27B（品質・軽量モデル）の `selfcheck`（3 課題＋2,206 位置ビット一致）と旧 0.4.2 DLL との貪欲出力一致・速度同等を確認しています。
* **Linux ソースビルド（`-DYSKN_WITH_INK2=ON`）の先読みツリー刷新**：ダウンロード済み Inkling-2 Mini フォルダー向け Linux 内蔵エンジンの先読みツリーを独自実装へ書き換え、旧 `__half2` エキスパートカーネルと絞り込み出力層（screened output head）を削除しました。あわせて `THIRD_PARTY_NOTICES.md` から不要になった第三者 MIT 表記を削除しています（[BUILDING.md](BUILDING.md#linux-inkling-2)）。

<a name="042-で変わったこと"></a>

**0.4.2 で変わったこと**（自動文脈バグ修正・Web UI 強化・エージェント5モデル対応）

* **16 GB・24 GB カードでの自動文脈計算と `--parallel N` の修正（[#37](https://github.com/yasakani-dev/yasakani/issues/37)）**：0.4.0 で既定 KV キャッシュを行単位 8 ビット（`YSKN_TB_CAP=0`・約 `36,000 B/tok`）に変更した際、自動文脈計算が KV5（`22,400 B/tok`）のままになっていた問題を修正しました。RTX 5080（16 GB）＋最速モデルでは自動で `65,536` トークン（または `--max-ctx 49152` 指定時）に `shead` を省いて VRAM 内に収め、`--max-ctx 32768` では `shead` を維持して全速で動きます。12 GB 省 VRAM プロファイルと `--parallel 2` 以上は KV5（`22,400 B/tok`）を使い、`cli.py` が `--parallel 2` 以上で `YSKN_TB_CAP=1` を自動設定します。あわせて `serve --parallel N` で単独実行へ戻る際（`frontier=True`）に例外が出ていた 0.4.0 以降の不具合も直しました。
* **ブラウザー画面とランチャーの使い勝手向上**：コード・テキストファイル添付と会話自動保存・Markdown 書き出し・返答の再生成や編集再送を追加しました。さらに未取得モデルの1クリック取得切替・編集コピー速度測定・Cursor / Cline / Continue 設定例も備えました。
* **公開用エージェント（`yasakani-harness-0.4.2.zip`）の更新**：旧 `0.1.0` の重複コードを除いてクイックスタートの `venv` を直接使い、全5モデルの切り替えに対応しました（`yskn.dll` と `yskn_inkling2.dll` は 0.4.0・0.4.1 と同一）。

<a name="041-で変わったこと"></a>

**0.4.1 で変わったこと**（軽量モデル 8.42 GB 追加・12 GB VRAM 自動プロファイル・RTX 5090 同条件比較）

本体の 400 行列を 2/3/4 bit 混合（`2.38 bpw`）で圧縮した **軽量モデル（8.42 GB）** と、11,500〜14,999 MiB のカードで作業領域縮小・`shead` 省略・KV5 パック（`YSKN_TB_CAP=1`）を自動適用する **12 GB 自動プロファイル** を追加しました（RTX 5090 での 12 GB 想定検証 16,384 ctx で `selfcheck` 合格・ピーク増加 `11.31 GiB`。12 GB 実機は未検証）。

RTX 5090 1枚での全4モデルおよび同サイズ 8.42 GB 外部 GGUF の同条件実測（`yskn.dll` 0.4.0〜0.4.2・`--max-ctx 32768`・512 トークン貪欲法 3 回中央値・思考文 20 窓 20,460 位置の BF16 参照比）：

| モデル / エンジン | 本体容量 | 目安 VRAM | 思考文 KL↓ | Top-1↑ | PPL↓ | 思考OFF (4課題) | 思考ON (4課題) | 編集 (JSONL / Code / 長JSONL) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **YASAKANI 最高品質** | 15.72 GB | 24GB〜 | **0.0040** | **97.31%** | **2.0663** | 398.8 tok/s | 315.2 tok/s | 2,036.1 / 1,899.1 / 1,898.2 |
| **YASAKANI 品質［推奨］** | 12.37 GB | 24GB〜 | 0.0125 | 95.26% | 2.0685 | 431.7 tok/s | 353.6 tok/s | 2,074.3 / 1,926.2 / 1,928.4 |
| **YASAKANI 最速** | 10.31 GB | 16GB〜 | 0.0307 | 93.06% | 2.0759 | 494.3 tok/s | **426.3 tok/s** | 2,095.9 / 1,969.8 / 1,943.4 |
| **YASAKANI 軽量モデル** | **8.42 GB** | 12GB〜 | **0.0741** *(KV5: 0.0739)* | **89.88%** | **2.1369** | **521.4 tok/s** | 387.9 tok/s | **2,115.8 / 1,881.5 / 1,874.7** |
| Unsloth `UD-IQ2_S` (`llama.cpp`+DFlash) | 8.42 GB | — | 0.0833 *(Q8: 0.0832)* | 89.12% | 2.1862 | 199.0 tok/s | 179.4 tok/s | 323.0 / 215.1 / 319.9 |
| GSQ-RCO `IQ2_XS` (`llama.cpp`+DFlash) | 8.42 GB | — | 0.1207 *(Q8: 0.1206)* | 87.39% | 2.2288 | 208.6 tok/s | 170.5 tok/s | 328.7 / 219.5 / 325.2 |

<a name="040-で変わったこと"></a>

**0.4.0 で変わったこと**（多段ブランチ先読みツリー・幅不変性・パターン置換再利用）

* **多段ブランチ先読みツリー（ω モード、既定オン）**：複数の分岐候補をツリー状に並列検証し、出力を1トークンも変えずに自由生成を高速化しました（RTX 5090・品質モデル・思考なし：`yasakani bench --n 256 --runs 3` 平均 `355.5 → 382.9 tok/s`〔`+7.7%`〕、6課題 Golden A/B `299.7 → 310.1 tok/s`〔`+3.5%`・不一致0件〕。`YSKN_OMEGA=0` でオフ）。
* **2〜64行ビット完全一致と決定性**：既定 KV を行単位 8 ビット（`YSKN_TB_CAP=0`）とし、全13幅で 16 行と argmax 差 0 件・NLL ビット差 0 件を達成しました。コピーループも時間計測に依存しない決定的動作（`det=1`）になりました。
* **パターン置換の再利用（`edit_copy` 強化）**：固定文字列の置換に加え、1〜2スロットの変数キャプチャ・順序入替・連番オフセット（±4）をモデル検証付きで自動再利用します。

<a name="020-で変わったこと"></a>
<a name="014-で変わったこと"></a>

<details>
<summary>0.2.0 / 0.1.4 の主な変更と、他8エンジンとの7分野比較表を開く</summary>

* **0.2.0（入力読込の高速化・置換再利用・最高品質モデル追加）**：RTX 5090・品質モデルで 8,192 / 32,768 トークンの初回読込が `4,248 → 5,153` / `3,774 → 4,647 tok/s`（1.21〜1.23倍）に向上し、既読長文の途中変更も直前の保存状態から 1.51〜4.21 倍で再読込します（[`docs/MEASUREMENTS.ja.md`](docs/MEASUREMENTS.ja.md#measurements-020)）。
* **0.1.4（最大64トークンの広い写し確認）**：RTX 5090・思考なしでコード編集・JSONL 編集・長い JSONL 編集が 0.1.2 比 1.67〜2.04 倍（最速モデル `2,025 / 2,298 / 2,099 tok/s`、品質モデル `2,008 / 2,243 / 2,056 tok/s`）になりました。自分の PC では `yasakani bench` と `yasakani bench --edit` で同じ課題を測定できます（[測り方](docs/FAQ.ja.md#編集の速さを自分のパソコンで測るには)）。

**他8エンジンとの7分野比較（RTX 5090 1枚・定格 600 W・1件ずつ・入力処理を除く生成 tok/s）**

最速モデルは7分野全てで他の8エンジンを上回りました（公開12問のうち最速モデルが反復または指示外のツール呼び出しになった3問は共通基準で除外）。

**思考なし**（各課題2回平均・YASAKANI は 11 月 15 日 v0.1.4 測定）：

| エンジン | コード | 物語 | 翻訳 | 構造化 | コード編集 | JSONL 編集 | 長い JSONL |
|---|---|---|---|---|---|---|---|
| **YASAKANI 最速モデル** | **512** | **195** | **479** | 882 | **2,025** | **2,298** | **1,214** |
| **YASAKANI 品質モデル** | 468 | 172 | 464 | **892** | 2,008 | 2,243 | 1,115 |
| MegaCapybara 1.39 Tiny | 465 | 164 | 268 | 599 | 441 | 658 | 666 |
| mkyt v0.3.2 | 395 | 181 | 374 | 555 | 423 | 634 | 639 |
| ignis v0.9.6 | 330 | 167 | 298 | 439 | 331 | 510 | 514 |
| NInfer（11/2 版） | 264 | 123 | 257 | 386 | 295 | 443 | 438 |
| vLLM 0.31.0 | 290 | 148 | 261 | 354 | 241 | 426 | 431 |
| SGLang 0.5.22 | 252 | 129 | 246 | 371 | 430 | 466 | 451 |
| llama.cpp b11700 | 242 | 133 | 232 | 337 | 244 | 360 | 362 |
| TensorFold 0.6.6 | 181 | 104 | 172 | 405 | 383 | 408 | 261 |

**思考あり**（課題ごとの最速回の分野平均・YASAKANI は 11 月 8 日測定 5 回、他は 2 回）：

| エンジン | コード | 物語 | 翻訳 | 構造化 | コード編集 | JSONL 編集 | 長い JSONL |
|---|---|---|---|---|---|---|---|
| **YASAKANI 最速モデル** | **337** | **287** | **497** | **536** | 667 | **1,108** | **704** |
| **YASAKANI 品質モデル** | 299 | 242 | 428 | 480 | **743** | 1,053 | 634 |
| MegaCapybara 1.39 Tiny | 290 | 206 | 308 | 429 | 550 | 663 | 516 |
| mkyt v0.3.2 | 244 | 196 | 348 | 384 | 378 | 603 | 454 |
| ignis v0.9.6 | 211 | 130 | 276 | 277 | 278 | 485 | 327 |
| NInfer（11/2 版） | 172 | 140 | 258 | 263 | 263 | 404 | 322 |
| vLLM 0.31.0 | 131 | 112 | 197 | 195 | 187 | 369 | 253 |
| SGLang 0.5.22 | 157 | 124 | 206 | 230 | 257 | 402 | 282 |
| llama.cpp b11700 | 140 | 122 | 184 | 197 | 206 | 349 | 221 |
| TensorFold 0.6.6 | 134 | 79 | 167 | 183 | 439 | 360 | 268 |

[測定条件・全回平均](docs/MEASUREMENTS.ja.md) · [再現用の記録とスクリプト](bench/README.ja.md) · [全バージョンの更新記録](docs/RELEASE_NOTES.ja.md)

</details>

<a name="コード編集を最後まで"></a>

* **コード編集の通し録画**：11月8日のカットなし録画では、最速モデルが Python ファイルを編集し、送信から **5.56 秒**で全文を返しました（17,701 件のテスト入力で元のコードと結果一致。[録画と検証記録](bench/20261108/demo/README_JA.md)）。

<a name="品質"></a>

* **元の BF16 モデルとの一致度（思考文 20 本・20,460 位置）**：上の 0.4.1 表の通り、第1候補一致率（Top-1）と KL ダイバージェンスは最高品質モデル **97.31%**（KL `0.0040`）・品質モデル **95.26%**（KL `0.0125`）・最速モデル **93.06%**（KL `0.0307`）・軽量モデル **89.88%**（KL `0.0741`）です。これは元のモデルと同じ次トークンを選ぶ近さの指標であり、課題の正答率そのものではありません。[13構成の品質比較](docs/MEASUREMENTS.ja.md#思考文の品質比較) · [自分で測る](tools/quality/)

<a name="max-quality-model"></a>

* **最高品質モデルの詳細**：本体 5/4 bit・出力層 5 bit・埋め込み 4 bit（15.72 GB）で変換した構成で、24 GB 以上のカードと YASAKANI 0.2.0 以降が要ります（16 GB カードには入りません）。生成速度は品質モデルの約 0.8〜0.9 倍です。24 GB カード（RTX 3090 Ti）での利用者報告は [#24](https://github.com/yasakani-dev/yasakani/issues/24)、測定詳細は [MEASUREMENTS](docs/MEASUREMENTS.ja.md#max-quality-model) にあります。

<a name="長い文脈"></a>

* **長い文脈とプレフィックス再利用**：文脈上限は 262,144 トークン（`--yarn2` で 524,288 トークン）です（同じ長い資料に続けて質問する時は資料部分を読み直さず、229,376 トークンの資料後の初回応答待ちが `116 秒 → 0.37 秒` に短縮）。0.5.0 からは 1 件処理・12 GB プロファイル・`--loop`・`--parallel N` の全てで共通の 4-bit **RotG4** KV キャッシュ（エンジン `17,408 B/tok`・自動見積 `18,000 B/tok`・フル 262,144 で `4,430 MiB`）を使います。[長文測定](docs/MEASUREMENTS.ja.md#最速モデルのkv5独自圧縮のキーバリューキャッシュ)

<a name="複数の依頼を同時に"></a>

## 複数の依頼を同時に処理する（試験的）

`yasakani serve --parallel N` を付けると、GPU 1枚で最大 N 件の依頼を同時に生成します（既定は `--parallel 1`）。0.5.0 からは `--parallel N` も共通の 4-bit **RotG4** KV キャッシュ（`18,000 B/tok`・枠あたり `336 MiB`）を使います。

```bat
yasakani serve --model-dir D:\models\qwen38-quality --parallel 4
```

* **制限**：試験的機能（RTX 5090 のみで検証）です。編集コピーは1件処理より遅くなり（0.42〜0.59倍）、自由生成12問は16件同時で合計スループット 1.1〜6.6 倍でした（最速モデル・思考なし）。プロンプト読込中と画像処理中は他の依頼が一時停止し、1件あたりの文脈長は N に応じて短くなります。`seed` を指定しない依頼は到着順で出力が変わります。[詳細と測定](docs/FAQ.ja.md#複数の依頼を同時に処理する試験的)

<a name="inkling-2-mini"></a>

## Inkling-2 Mini（試験的・24 GB 以上）

Thinking Machines Lab が公開した MoE 言語モデル [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（264億重み・Apache-2.0、[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) 適用）を、同梱の2つ目のライブラリ `yskn_inkling2.dll` で動かします。

* **一番簡単な使い方**：`START.cmd` のモデル選択で **5** を選ぶか（`START.cmd --model inkling2`）、ブラウザー画面の「モデル・状態」タブで **「取得して切り替える」** を押します。変換済みモデル一式（[Inkling-2-Mini-YASAKANI-quality](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)・静止画用 `inkling_2_mini_vision.yskn` 込み約 15.9 GB）を自動取得して点検します。
* **対応機能と制限**：静止画入力（0.3.5〜、PNG / JPEG / WebP / GIF / BMP / TIFF、ブラウザー画面の「画像」ボタンまたは `chat --image` / OpenAI 互換 `data:` URI）、`yasakani serve` でのツール呼び出し、付属ドラフターによる出力不変の先読み（`--draft auto`）に対応しています。依頼は **1件ずつ**（`--parallel` と `bench --edit` は非対応）で、**24 GB 以上の RTX カード** が必要です。

<a name="inkling-2-mini-033"></a>

* **速い道（0.3.3 / 0.3.4〜、0.5.0 で 4-bit RotG4-128 へ刷新・既定 `--fast auto`）**：RTX 30・40・50 カードでキャリブレーション不要の 4-bit **RotG4-128** キャッシュ（`9,216 B/pos`、旧 8-bit MXFP8 を置換）と高速アテンション（RTX 50 では 4-bit NVFP4 Tensor Core も使用）を有効化します。RTX 5090（0.5.0・`--scheme quality`・貪欲法）では `16K / 32K` の GPU メモリーが `20,144 / 20,440 MiB`（`+296 MiB` 増分）、32K 入力読込 `1,511.9 tok/s`・生成 `324.5 tok/s` でした（旧 0.3.3〜0.4.4 MXFP8 時の参考値：4K / 32K / 128K 読込 `1,826 / 1,755 / 1,377 tok/s`、`--fast off` で 0.3.2 とビット完全一致に戻せます。`--copy auto` で試験的な編集コピーも有効化可能）。RTX 3090 Ti での利用者報告は [#29](https://github.com/yasakani-dev/yasakani/issues/29) にあります。

<details>
<summary>Inkling-2 Mini の手動取得・変換コマンドを開く</summary>

起動ファイルのフォルダーで `yasakani_env.cmd` を実行すると `hf`・`python`・`yasakani` にパスが通ります。変換済みコピーを手で取得する場合：

```bat
hf download yasakani-dev/Inkling-2-Mini-YASAKANI-quality --local-dir D:\models\inkling2-mini-quality
yasakani verify --model-dir D:\models\inkling2-mini-quality
START.cmd --model-dir D:\models\inkling2-mini-quality
```

元の公開重みから自分で変換する場合（`--scheme quality` で 15.05 GB 圧縮版、`--vision` で画像ファイルを出力）：

```bat
cd /d C:\yasakani
yasakani_env.cmd
hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir D:\models\Inkling-2-Mini-hf
python C:\src\yasakani\tools\convert\inkling2_convert.py --source D:\models\Inkling-2-Mini-hf --out D:\models\inkling2-mini-quality --scheme quality --vision
yasakani verify --model-dir D:\models\inkling2-mini-quality
yasakani selfcheck --model-dir D:\models\inkling2-mini-quality
START.cmd --model-dir D:\models\inkling2-mini-quality
```

Linux でのソースビルド手順（`libyskn.so` 内蔵版 [#28](https://github.com/yasakani-dev/yasakani/pull/28)・[#30](https://github.com/yasakani-dev/yasakani/pull/30)・[#32](https://github.com/yasakani-dev/yasakani/pull/32) および `libyskn_inkling2.so` 版 [#33](https://github.com/yasakani-dev/yasakani/pull/33)）は [BUILDING.md](BUILDING.md#linux-inkling-2) を参照してください。[よくある質問](docs/FAQ.ja.md#inkling-2-mini) · [オプション詳細（英語）](python/README.md#inkling-2-mini-experimental)

</details>

<a name="gemma-4-31b"></a>

## Gemma 4 31B（試験的・24 GB 以上）

Google が公開した Dense 言語モデル [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)（31B・Apache-2.0）と補助ドラフター由来の重みを、`yskn.dll`（Linux は `libyskn.so`）に統合した試験対応モデルです。

* **一番簡単な使い方**：`START.cmd` のモデル選択で **6** を選ぶか（`START.cmd --model gemma4`）、ブラウザー画面の「モデル・状態」タブで **「取得して切り替える」** を押します。変換済みモデル一式（[Gemma-4-31B-YASAKANI-3bit](https://huggingface.co/yasakani-dev/Gemma-4-31B-YASAKANI-3bit)・合計約 14.3 GB）を自動取得して点検します。
* **対応機能と制限**：思考生成（`reasoning_content` 分離）・最大 64 行の広い写し確認（`widecheck`）・`yasakani selfcheck`・`yasakani serve` ストリーミングに対応しています。文章のみ・**1件ずつ**（`--parallel` と `--yarn2` は非対応）・**24 GB 以上の RTX カード**（0.5.0 の RotG4 により `22,016 B/tok`・65K 時 KV `3.20 GB`、24 GB・32 GB とも自動文脈は最大 `65,536` トークン）が対象です。実機検証は RTX 5090 のみです。
* **量子化方式と自前変換**：方式・ファイル形式・変換コードは全て Apache-2.0 で公開しています（[`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py) · [変換ガイド](tools/convert/README.md#gemma-4-31b) · [ファイル形式](docs/FORMAT.ja.md)）。FP8 重みそのままには非対応で、2〜5 bit の独自トレリス量子化専用です。配布中の 3-bit（`--bits 6`）以外に 4-bit（`--bits 8`）や 5-bit（`--bits 10`）も指定できます（4・5-bit 版の変換と動作は未確認）。

<details>
<summary>Gemma 4 31B の手動取得・自前変換コマンドを開く</summary>

```bat
hf download yasakani-dev/Gemma-4-31B-YASAKANI-3bit --local-dir D:\models\gemma4-31b-3bit
yasakani verify --model-dir D:\models\gemma4-31b-3bit
yasakani selfcheck --model-dir D:\models\gemma4-31b-3bit
START.cmd --model-dir D:\models\gemma4-31b-3bit
```

元の公開重みから自分で変換する場合は [`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py)（手順は [tools/convert/README.md](tools/convert/README.md#gemma-4-31b)）を使います。

</details>

<a name="convert-yourself"></a>

## 自分でモデルを変換・量子化する（Apache-2.0 全公開）

YASAKANI が配布している全モデルの量子化方式・ファイル仕様・CUDA 探索カーネル・変換スクリプトは全てリポジトリ内で公開しています（[変換ガイド](tools/convert/README.md) · [技術解説](docs/TECHNOLOGY.ja.md) · [ファイル形式](docs/FORMAT.ja.md)）。

| モデル系統 | 公開変換ツール | 対応する量子化方式 |
|---|---|---|
| **Qwen3.8-27B** | [`tools/convert/yskn_convert.py`](tools/convert/yskn_convert.py)＋[`trellis_search.cu`](tools/convert/native/trellis_search.cu) | 独自トレリス格子量子化（2/3/4/5 bit：`K=4/6/8/10`、FP8 非対応） |
| **Gemma 4 31B** | [`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py)＋[`trellis_search.cu`](tools/convert/native/trellis_search.cu) | 独自トレリス格子量子化（2/3/4/5 bit：`K=4/6/8/10`、配布は 3-bit、FP8 非対応） |
| **Inkling-2 Mini** | [`tools/convert/inkling2_convert.py`](tools/convert/inkling2_convert.py)＋[`inkling2_quant.py`](tools/convert/inkling2_quant.py) | 公開重みそのまま / NVFP4＋MXFP8 混合（`--scheme quality`） |

## コミュニティの変換

[`tools/convert/`](tools/convert/) を使ってコミュニティの方が公開している変換ファイルです（**当プロジェクトでの検証・保守対象外**であり、各作成者が管理しています）。

* **Arete-27B**（作成：[@audreyt](https://github.com/audreyt)）：Nous Research の [NousResearch/Arete-27B](https://huggingface.co/NousResearch/Arete-27B) を品質モデル設定で変換した構成です（[audreyt/Arete-27B-YASAKANI-quality](https://huggingface.co/audreyt/Arete-27B-YASAKANI-quality/tree/659effbdf9dc103fcc053e3da7858bcff7f14cc9)、リビジョン `659effb`、KL `0.0116` / Top-1 `95.64%`）。
* **Arete-27B-pi**（作成：[@audreyt](https://github.com/audreyt)）：Arete-27B に harness-hub の pi 用コーディングアダプターを合成して変換した構成です（[audreyt/Arete-27B-pi-YASAKANI-quality](https://huggingface.com/audreyt/Arete-27B-pi-YASAKANI-quality/tree/7a0670eaa25753ed82aa1e31f1d943d6ff582be0)、リビジョン `7a0670e`、[#23](https://github.com/yasakani-dev/yasakani/pull/23)、KL `0.01127` / Top-1 `95.57%`）。

<a name="仕組み簡単に"></a>
<a name="ドキュメントと開発参加"></a>

## リポジトリの構成とドキュメント

YASAKANI は重みの圧縮形式と GPU カーネルを一体設計し、編集では未変更行を最大64トークンまとめて検証することで書き戻し時間を大幅に短縮しています。

| フォルダー | 内容 |
|---|---|
| [`quickstart/`](quickstart/) | Windows 用ワンクリック起動キット（`START.cmd`・`quickstart.py`・ブラウザー UI `chat.html`） |
| [`python/`](python/) | CLI（`chat` / `serve` / `bench` / `selfcheck` / `verify` / `info`）と OpenAI 互換サーバー（[python/README.md](python/README.md)） |
| [`src/`](src/), [`include/`](include/) | C++ / CUDA 推論エンジン本体（`yskn.dll` および `src/inkling2/` の `yskn_inkling2.dll`。[BUILDING.md](BUILDING.md)） |
| [`harness/`](harness/) | ブラウザーで動くローカルコーディングエージェント起動キット（DeepSeek Harness 連携・全6モデル対応） |
| [`tools/`](tools/) | `.yskn` 検証デコーダー、モデル変換器（`convert/`）、品質・速度の再計算スクリプト（[tools/README.md](tools/README.md)） |
| [`docs/`](docs/) | [技術解説](docs/TECHNOLOGY.ja.md) · [ファイル形式](docs/FORMAT.ja.md) · [測定詳細](docs/MEASUREMENTS.ja.md) · [FAQ](docs/FAQ.ja.md) · [更新履歴](docs/RELEASE_NOTES.ja.md) |
| [`bench/`](bench/) | 他エンジン比較・品質測定・実演録画の生ログと再現スクリプト一式（[bench/README.ja.md](bench/README.ja.md)） |

<a name="エージェントとして使う"></a>

* **エージェントとして使う**：Cursor / Cline / Roo Code / Continue からはブラウザー画面の「API 接続」タブの設定でそのまま接続できます。また、リリースページの `yasakani-harness-0.4.3.zip` を使うと、ファイルの読み書きやコマンド実行を行うブラウザーエージェント画面が開きます（0.4.3 から軽量モデル 12 GB〜・Inkling-2 Mini・Gemma 4 31B を含む全6モデルに対応。[導入手順](harness/HARNESS_README.txt) · [開発に参加](CONTRIBUTING.md)）。

<a name="支援"></a>

## 支援とライセンス

YASAKANI は日本で個人開発しています。いただいたご支援は、24 GB・16 GB・12 GB RTX 実機での検証機材や Linux 公式対応の開発に充てています。掲載をご希望の方はリポジトリと今後の版のクレジットでご紹介します。[CAMPFIRE（日本国内）](https://camp-fire.jp/projects/992233/view) · [GitHub Sponsors](https://github.com/sponsors/yasakani-dev)

<a name="ライセンス"></a>

Apache License 2.0 で公開しています。[ライセンス](LICENSE) · [著作権表示](NOTICE) · [第三者の著作物](THIRD_PARTY_NOTICES.md) · [更新履歴と寄稿者](docs/RELEASE_NOTES.ja.md)
