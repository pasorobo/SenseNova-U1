# SenseNova-U1 技術リポート (日本語版)

> 本ドキュメントは `OpenSenseNova/SenseNova-U1` リポジトリのソースコードと既存ドキュメントを精読し、
> プロジェクト全体の構成・モデル設計・処理フロー・推論基盤・評価系を体系的にまとめた技術レポートです。
> 既存の `README.md`, `docs/parameter_breakdown.md`, `docs/inference_infra.md`, `docs/deployment.md`,
> `docs/prompt_enhancement.md` などを補完する位置付けで、特に **コードレベルの処理の流れ** に焦点を当てています。

---

## 1. プロジェクト概要

**SenseNova-U1** は、マルチモーダルの **理解 (Understanding)・推論 (Reasoning)・生成 (Generation)** を
モノリシックなアーキテクチャ上で統一的に扱うネイティブマルチモーダルモデル群です。

中核は **NEO-Unify** と呼ばれる新規アーキテクチャで、従来モデルが頼ってきた
**Visual Encoder (VE)** および **Variational Auto-Encoder (VAE)** を用いず、
ピクセル ↔ 言語の情報を端から端まで一つの大規模言語モデル上で扱います。

### 1.1 公開モデル

| モデル | パラメータ規模 | 形態 |
| :--- | :--- | :--- |
| `SenseNova-U1-8B-MoT-SFT` | 8B MoT (×32 ダウンサンプル) | SFT 版 |
| `SenseNova-U1-8B-MoT` | 8B MoT | T2I RL 学習後の最終版 |
| `SenseNova-U1-8B-MoT-LoRA-8step-V1.0` | 0.4B (LoRA) | 8 ステップ高速化 LoRA |
| `SenseNova-U1-A3B-MoT-SFT` | A3B MoT | SFT 版 (MoE バックボーン) |
| `SenseNova-U1-A3B-MoT` | A3B MoT | RL 学習後の最終版 |

`8B-MoT` の "8B" は **理解側 ~8B + 生成側 ~8B** を指す **Mixture-of-Transformers (MoT)** 構成
であり、`docs/parameter_breakdown.md` のとおり実測の合計は約 **17.55B** です。

### 1.2 主要ユースケース

- 画像理解・VQA・エージェント志向の視覚問題
- テキストから画像 (T2I) 生成 (一般・推論プロンプト・インフォグラフィック)
- 画像編集 (Image Editing / it2i)
- テキストと画像を交互に出力する Interleaved Generation
- 視覚言語動作 (VLA) と World Modeling への拡張余地

---

## 2. リポジトリ構成

```
SenseNova-U1/
├── pyproject.toml             # uv によって管理される依存とビルド設定
├── README.md / README_CN.md   # 英語/中文 README
├── apps/
│   └── comfyui/               # ComfyUI カスタムノード (API + ローカル推論)
├── docs/                      # 公開ドキュメント (本リポートもここに配置)
├── evaluation/                # ベンチマーク再現スクリプト
│   ├── docs/                  # 評価カテゴリの README
│   ├── easi/                  # 視覚理解 (LightLLM + EASI/VLMEvalKit)
│   ├── gen/                   # 画像生成評価 (BizGenEval, IGenBench, LongText, CVTG, TIIF)
│   ├── interleave/            # Interleave 系 (BabyVision, OpenING, Realunify, Unimmmu)
│   └── understanding/         # neo-evalscope ベース評価
├── examples/                  # 推論サンプル (t2i / editing / interleave / vqa / serving)
├── scripts/
│   └── inspect_model_params.py  # パラメータ集計スクリプト
└── src/sensenova_u1/
    ├── __init__.py            # transformers Auto* への登録、互換性チェック
    ├── models/neo_unify/      # NEO-Unify 本体
    ├── prompt_enhance/        # 短いプロンプトを VLM で拡張するクライアント
    └── utils/                 # プロファイラ / LoRA マージ / パラメータ集計 など
```

`pyproject.toml` では `python>=3.11,<3.12`, `torch==2.8.0` (CUDA 12.8 ホイール固定),
`transformers==4.57.1` が指定されており、
`flash-attn` はオプション extra (`[flash]`) として提供されます。

---

## 3. NEO-Unify アーキテクチャ

NEO-Unify は **「言語と画像を単一の大規模 Transformer で end-to-end に扱う」** ことを目的に、
理解パスと生成パスの**双子トランスフォーマ (MoT)** を共有テキスト I/O で接続する構造を取ります。
コードでは `src/sensenova_u1/models/neo_unify/` 以下に集約されています。

### 3.1 主要モジュール

| ファイル | 役割 |
| :--- | :--- |
| `configuration_neo_chat.py` | `NEOChatConfig` / `NEOLLMConfig` (Qwen3Config 派生) を定義。`vision_config` と `llm_config` をネスト |
| `configuration_neo_vit.py` | `NEOVisionConfig` (パッチサイズ・隠れ次元・解像度範囲・RoPE 設定) |
| `modeling_neo_vit.py` | `NEOVisionModel` (VE 不使用、Conv2d パッチ埋め込み + 2D RoPE のみ) |
| `modeling_qwen3.py` | NEO-Unify 仕様にカスタムされた Qwen3 LLM (FA3/SDPA 切り替え、画像セグメント対応マスク等) |
| `modeling_fm_modules.py` | 生成パスの **Flow Matching** 用モジュール (TimestepEmbedder, FlowMatchingHead, ConvDecoder 等) |
| `modeling_neo_chat.py` | 統合エンジン。`t2i_generate` / `it2i_generate` / `interleave_gen` / `chat` を実装 |
| `conversation.py` | チャットテンプレート (system message, ロール, 区切り) |
| `utils.py` | `smart_resize` / `load_image_native` / 生成用システムメッセージ など |

### 3.2 ビジュアル経路 — VE/VAE フリーの設計

`NEOVisionEmbeddings` (`modeling_neo_vit.py`) は次の手順でピクセルをトークン化します。

1. 入力 `(N_total, 3, patch, patch)` を `Conv2d(stride=patch_size)` でパッチ埋め込み。
2. **2D RoPE** を 1D RoPE × 2 軸で適用 (`apply_2d_rotary_pos_emb`)。位置は画像ごとの `(grid_h, grid_w)` から動的に再構成。
3. `Conv2d(stride=downsample_factor)` で空間方向に追加ダウンサンプルしながら **LLM の隠れ次元** へ射影 (`dense_embedding`)。
4. 結果のトークン列を画像単位で連結し、テキストトークンと同じ Transformer に投入。

ここで重要な設計上の特徴は次のとおりです。

- **VE 不使用**: ViT 級のセマンティック抽出器を別ネットワークとして持たず、LLM 自身が表現を学ぶ。
- **VAE 不使用**: 生成側も潜在 VAE を経由せず、`Flow Matching` でピクセル空間に近いトークンを直接予測。
- **ネイティブ解像度**: `smart_resize` (`utils.py`) が `[min_pixels, max_pixels]` の範囲内で
  `factor` 倍数に丸めるため、固定矩形にクロップせず多様なアスペクト比をそのまま扱える。

### 3.3 Mixture-of-Transformers (MoT) と共有 I/O

`NEOChatModel.__init__` では、視覚モジュールを **理解用 / 生成用** に二系統用意し、
LLM 側 (Qwen3ForCausalLM) は単一インスタンスでありながら**専用エキスパート (`_mot_gen` 重み)** を持ちます。

```
self.vision_model           # 理解側ビジョン (VE 代替)
self.fm_modules["vision_model_mot_gen"]  # 生成側ビジョン (条件画像/前ステップ画像のエンコード)
self.fm_modules["timestep_embedder"]     # フロー時刻埋め込み
self.fm_modules["fm_head"]               # FlowMatchingHead または ConvDecoder
self.language_model                       # Qwen3 (テキスト共通 + _mot_gen 別エキスパート)
```

`docs/parameter_breakdown.md` における 3 グループ分類は次のように対応します。

| グループ | 対応モジュール | パラメータ数 (8B-MoT) | 比率 |
| :--- | :--- | :--- | :--- |
| `understanding_transformer` | `vision_model.*` + 非 `_mot_gen` の LLM 重み | 8.121B | 46.27% |
| `generation_transformer` | `fm_modules.*` + `_mot_gen` LLM 重み | 8.186B | 46.64% |
| `shared` | `language_model.model.embed_tokens.weight`, `language_model.lm_head.weight` | 1.245B | 7.09% |

理解パス・生成パスのいずれも `shared` を経由するため、forward 時に通る重みは
それぞれ ~9.37B / ~9.43B となります。`scripts/inspect_model_params.py` を実行することで、
任意のチェックポイントに対してこの内訳を再計算できます。

### 3.4 アテンション実装の切り替え

`modeling_qwen3.py` 冒頭にバックエンドディスパッチが定義されています。

- `set_attn_backend("auto"|"flash"|"sdpa")` で手動切替。
- `flash_attn` が import 可能なら自動的に FA を選択。失敗時は `_sdpa_attn_func` で
  `torch.nn.functional.scaled_dot_product_attention` にフォールバック (`[B, S, H, D]` レイアウト調整付き)。
- GQA (Grouped-Query Attention) を SDPA でも吐き出せるよう、KV ヘッドを `repeat_interleave` で複製。

NEO-Unify のハイブリッドマスク (テキストは causal, 画像トークンはテキスト前置詞 + 画像セグメント全体)
は、本リポジトリ標準の Triton 実装に加え、フォーク [`WANDY666/flash-attention`](https://github.com/WANDY666/flash-attention)
の **FA3** で M-block 単位最適化されています (`docs/inference_infra.md` 参照)。

---

## 4. 推論処理フロー

`NEOChatModel` には用途別に 4 つの主要 API が用意されています。
すべて `transformers.AutoModel` 経由で呼ばれ、`sensenova_u1/__init__.py` の
`_register()` で `AutoConfig.register("neo_chat", ...)` が初期化時に走るため
`trust_remote_code=True` は不要です。

| メソッド | 用途 | 代表的な examples スクリプト |
| :--- | :--- | :--- |
| `chat(...)` | VQA / マルチターン理解 | `examples/vqa/inference.py` |
| `t2i_generate(...)` | テキスト→画像 (推論モード対応) | `examples/t2i/inference.py` |
| `it2i_generate(...)` | 画像編集 (image-to-image) | `examples/editing/inference.py` |
| `interleave_gen(...)` | テキスト+画像の交互生成 | `examples/interleave/inference.py` |

### 4.1 共通前処理: ネイティブ解像度パッチ化

`load_image_native` (`models/neo_unify/utils.py`) が以下を一括して実行します。

```
PIL.Image → RGBA→RGB(白埋め) → smart_resize(factor=patch/dr)
          → Normalize(IMAGENET_MEAN/STD)
          → preprocess_pixel_values(patch_size=16)  # → (N_patch, c*patch²) と grid_hw
```

返り値はフラット化されたピクセル列 `(N, c·p²)` と `grid_hw=(H/p, W/p)` で、
そのまま `NEOVisionModel.forward(pixel_values, grid_hw=...)` に渡せます。

### 4.2 t2i_generate (テキスト→画像)

`modeling_neo_chat.py:1619` 以降に実装されています。基本フローは以下のとおり。

1. **テキスト前段**: `_build_t2i_query` が会話テンプレートでプロンプトを整形し、
   `_build_t2i_text_inputs` がトークン列と `(t, h, w)` の 3D 位置インデックスを構築。
   `create_block_causal_mask` でテキスト causal の attention mask を生成。
2. **think モード (任意)**: `--think` 指定時は `_generate_think` が `<think>` トークンの後の
   推論テキストを自己回帰デコードし、`</think>` トークンで切り上げる。
3. **CFG キャッシュ準備**: 条件付き / 画像なし無条件 / テキスト無条件 の 3 系統を別々に prefill し、
   `prepare_flash_kv_cache` で `[B, S, H, D]` レイアウトの **flash 用 KV キャッシュバッファ**を確保。
4. **Flow Matching 推論ループ**: `timesteps = linspace(0,1,num_steps+1)` を `_apply_time_schedule`
   (`standard` / `dynamic`) でシフトし、各ステップで以下を行う。
   - 現状画像 `image_prediction` をパッチ化、生成側ビジョンで埋め込み (`extract_feature(gen_model=True)`)。
   - `timestep_embedder` (および `noise_scale_embedder`) を加算。
   - `_t2i_predict_v` で LLM 経由の流速 `v_pred` を予測。`use_pixel_head=True` の場合は
     最終層の隠れ状態を `ConvDecoder` で 2D 画像に戻して再パッチ化、
     そうでなければ `FlowMatchingHead` (Deep AdaLN MLP) または浅い MLP を使用。
   - **CFG**: `cfg_scale` (テキスト) と `img_cfg_scale` (画像) を独立に組み合わせ可能。
     `cfg_norm` は `none/global/channel/cfg_zero_star` から選択。
   - Euler 1 ステップ更新 `z = z + (t_next - t) * v_pred` → `unpatchify` で画像更新。
5. **解像度バケット**: `examples/t2i/inference.py` で 1:1 / 16:9 / 3:2 など 11 通りを定義。
   バケット外も入力可能だが品質は低下する旨の警告が出る。

`SenseNova-U1-8B-MoT-LoRA-8step-V1.0` を併用する場合は `--cfg_scale 1.0 --num_steps 8`
で動作し、推論ステップが 50 → 8 に削減されます (詳細は `docs/base_vs_distill.md`)。

### 4.3 it2i_generate (画像編集)

`modeling_neo_chat.py:1298` の実装は `t2i_generate` の派生で、入力画像を理解側ビジョンでエンコードし、
プロンプトテンプレートの `<image>` プレースホルダーを `IMG_START_TOKEN + IMG_CONTEXT_TOKEN×N + IMG_END_TOKEN`
へ展開してから上記 4.2 と同じ Flow Matching ループに入ります。

`examples/editing/inference.py` では、
- `--input_max_pixels auto` で参照画像数に応じて 1 枚あたりの最大ピクセル数を `2×2048²` 予算から動的配分。
- `_resize_to_max_budget` が **入力前** に `smart_resize` でサイズ調整。
- `--width/--height` 未指定時は最初の入力画像のアスペクト比に合わせ、
  32 倍数 (`_IMAGE_GRID_FACTOR`) にスナップした **約 2048×2048** 相当の出力解像度を自動決定。

### 4.4 interleave_gen (交互生成)

`modeling_neo_chat.py:954` 以降の `interleave_gen` は、Think Mode と Non-Think Mode をサポートする
**画像とテキストを混在出力**する API です。

- `interleave_gen_image_only` (650 行〜) は事前に与えられた `gt_text` の `<image>` 区切りに沿って
  指定箇所で画像を挿入する解析しやすいバージョン (主に評価用)。
- `interleave_gen` 本体では `<image1>`, `<image2>` … のタグを LLM が自己回帰的に生成し、
  タグを検出した時点で **その場で Flow Matching ループに分岐**して画像を生成、
  生成結果を再エンコードしてキャッシュに戻し、続きのテキストを生成する流れになります。
- 3 系統 (条件 / テキスト無条件 / 画像無条件) の KV キャッシュをそれぞれ `append_image_to_cache`
  / `append_ids_to_cache` で同期更新することで CFG を維持。

### 4.5 chat (VQA)

`modeling_neo_chat.py:1789` の `chat` は HuggingFace `generate` ベースの素直な実装で、
`<image>` プレースホルダー → 画像トークン展開 → ViT 埋め込み差し替え (`input_embeds[selected] = vit_embeds`)
の後、`self.generate(...)` で通常の自己回帰生成を行います。`history` を返すことで多ターン対話に対応。

### 4.6 推論パラメータの実装上の特徴

- **Time Schedule**: `_apply_time_schedule` は `standard` (`shift * sigma / (1 + (shift-1)*sigma)`) と
  `dynamic` (`mu` を画像トークン数から線形補間し `exponential` または `linear` シフト) を提供。
- **Noise Scale**: `noise_scale_mode` に `resolution` / `dynamic` / `dynamic_sqrt` が指定された場合、
  画像系列長から動的に `noise_scale` を決定。`add_noise_scale_embedding=True` の場合は
  `noise_scale_embedder` の出力を timestep 埋め込みに加算する。
- **CFG zero-star**: `optimized_scale(positive_flat, negative_flat)` が
  `v_cond^T v_uncond / ||v_uncond||²` を計算し、CFG-Zero* の重みを導出 (`@torch.cuda.amp.autocast(fp32)`)。

---

## 5. CLI サンプルとパラメータ

`examples/` 以下のスクリプトはどれも単独で動く設計で、`sensenova_u1` パッケージに加え
`torch`, `transformers`, `pillow`, `numpy` (任意で `tqdm`, `flash-attn`) のみで動作します。

### 5.1 推奨デフォルト

| タスク | コマンド断片 |
| :--- | :--- |
| T2I | `--cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50` |
| T2I 推論モード | 上記に `--think --print_think` |
| 編集 | `--cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50` |
| Interleave | `--resolution 16:9 --output_dir outputs/interleave/` |
| VQA (サンプリング) | `--max_new_tokens 8192 --do_sample --temperature 0.6 --top_p 0.95 --top_k 20 --repetition_penalty 1.05` |

### 5.2 解像度バケット

`SUPPORTED_RESOLUTIONS` は ~2K ピクセル相当の 11 バケット (1:1 = 2048², 16:9 = 2720×1536, 3:1 = 3456×1152 など)。
Interleave 用は容量を抑えた別バケット (1:1 = 1536² など) を使用。

### 5.3 InferenceProfiler

`src/sensenova_u1/utils/profiler.py` は CLI から `--profile` で呼び出せる軽量プロファイラです。
モデルロード時間と各生成ブロックを CUDA 同期込みで計測し、ピーク GPU メモリ
(`torch.cuda.max_memory_allocated/reserved`) と **画像トークン (32 px グリッド) あたりのコスト**
を表形式で出力します。

---

## 6. プロンプト強化システム

`src/sensenova_u1/prompt_enhance/` は短いユーザー入力を **強力な外部 LLM** で展開し、
インフォグラフィックを中心とした T2I の品質を底上げする補助機能です。

```
PromptEnhancer (enhancer.py)
  └─ VlmAdapter (adapters/vlm_adapter.py)
        ├─ ChatCompletionsVlmAdapter   # OpenAI / Gemini / SenseNova / Kimi 系
        └─ AnthropicVlmAdapter         # Anthropic /v1/messages
```

### 6.1 起動経路

```bash
export U1_ENHANCE_API_KEY=...                                # 必須
export U1_ENHANCE_BACKEND=chat_completions                   # default
export U1_ENHANCE_ENDPOINT=https://...chat/completions       # default は Gemini
export U1_ENHANCE_MODEL=gemini-3.1-pro

python examples/t2i/inference.py --enhance --print_enhance ...
```

`PromptEnhancer.from_env(...)` が `make_adapter_from_env` を介して上記 4 環境変数を解決し、
`templates/infographic_system.md` をシステムプロンプトとして指定の VLM/LLM を呼び出します。

### 6.2 推奨バックエンド (docs/prompt_enhancement.md より)

| モデル | バックエンド | 用途 |
| :--- | :--- | :--- |
| Gemini 3.1 Pro | `chat_completions` | 既定。構造化されたインフォグラフィック品質が最高 |
| SenseNova 6.7 Flash-Lite | `chat_completions` | 中文コンテンツで Gemini に肉薄、低コスト |
| Anthropic Claude (Sonnet/Opus) | `anthropic` | タイポグラフィに強い |
| Kimi 2.5 / Qwen3.6-Plus 等 | `chat_completions` | 中文向け候補 |

非同期 (`aenhance`) と同期 (`enhance`) の両 API を提供し、同期 API は
内部で `asyncio.run` を新規発火するため既存ループ内では使用不可です。

---

## 7. 推論基盤 (LightLLM + LightX2V)

本番運用では **理解側 (LightLLM)** と **生成側 (LightX2V)** を切り離す
**Disaggregated Architecture** が公式に推奨されています (`docs/inference_infra.md` 参照)。

### 7.1 設計思想

- 理解と生成は実行特性が大きく異なるため、スケジューリング・並列化・GPU 割当を独立化。
- 共有メモリ + 高速な転送カーネルで両エンジン間を低オーバヘッドに接続。
- 同一 GPU 上で別プロセス起動する `colocate` と、別 GPU 群に分ける `separate` の 2 モード。

### 7.2 マルチモーダル Prefill 用ハイブリッドマスク

NEO-Unify ではテキストは causal、画像行は **テキスト前置詞 + 画像スパン全体** にアテンションする必要があり、
これを表現するため Triton/FA3 の双方に `image_token_tag` 引数を追加しています。
M-block ごとに OR-reduce することで、純テキスト行のブロックは通常の causal 範囲を維持し、
画像行を含むブロックのみ K-range を画像スパンへ拡張する最適化を行っています。

### 7.3 ベンチマーク

`docs/inference_infra.md` の表より抜粋。

| 構成 | 1 ステップ遅延 | 2048² エンドツーエンド |
| :---: | :---: | :---: |
| H100 / TP2+CFG2 / colocate | 0.158 s | 9.23 s |
| H200 / TP2+CFG2 / colocate | 0.152 s | 9.54 s |
| 5090 / TP2+CFG2 / separate | 0.415 s | 23.04 s |
| L40S / TP2+CFG2 / separate | 0.443 s | 25.62 s |

Triton 比 FA3 のハイブリッドマスクは **2.34×〜3.20×** の高速化が確認されており、
特に長系列 (`max_seq_len=65536`) で高い倍率を示します。

### 7.4 デプロイ

公式 Docker イメージ `lightx2v/lightllm_lightx2v:20260407` を使用し、
`--enable_multimodal_x2i` `--x2i_server_deploy_mode {colocate,separate}` `--x2i_server_used_gpus`
などのフラグで構成を切り替えます。`separate` モードでは

- **Default**: 理解 `tp=1` + 生成 1 GPU (連続性重視)
- **Understanding-expanded**: 理解 `tp=2` + 生成 1 GPU (理解 QPS 主導時)
- **Generation-expanded**: 理解 `tp=1/2` + 生成 2/4 GPU + 並列設定 JSON

の 3 プロファイルが推奨され、量子化は **理解 BF16 + 生成 FP8** や **両側 FP8 (`--quant_type fp8w8a8`)**
を独立に組み合わせ可能です。

---

## 8. ComfyUI 統合 (`apps/comfyui`)

`apps/comfyui/install.py` で ComfyUI の `custom_nodes/` にシンボリックリンクを張り、
次のノードを利用可能にします。

| ノード | 概要 |
| :--- | :--- |
| `SenseNova Image Generate` | U1-Fast クラウド API での T2I |
| `SenseNova Chat` / `Vision URL` / `Vision Image` | クラウド API ユーティリティ |
| `SenseNova Prompt Builder` | プロンプト整形 (LLM ベース) |
| `SenseNova U1 Local Loader` | ローカル / HF チェックポイント読み込み |
| `SenseNova U1 Local Text to Image` | ローカル `t2i_generate` 呼び出し |
| `SenseNova U1 Local Image Edit` | ローカル `it2i_generate` 呼び出し |
| `SenseNova U1 Local Interleave` | ローカル `interleave_gen` 呼び出し |
| `SenseNova Interleave Preview` | 順序付き画像/テキストの可視化 |

API トークンは ComfyUI ワークフローへ保存されないよう、`SN_API_KEY` / `SN_BASE_URL` の環境変数 (`.env`) で渡します。
ローカル推論ノードは `t2i_generate` 等の独自ループを直接ドライブするため、ComfyUI の `KSampler` ベースのワークフローには
そのままは差し込めず、画像 IO や後処理ノードと組み合わせて使用します。

---

## 9. 評価フレームワーク

### 9.1 evaluation/easi (視覚理解)

VLMEvalKit / EASI / lmms-eval を Git submodule として取り込み、`scripts/setup.sh` で
LightLLM サーバ + EASI 用 `.venv-lightllm` を一括セットアップ。

```bash
bash evaluation/easi/scripts/setup.sh
MODEL=8b-mot GPUS=0,1 TP=2 bash evaluation/easi/scripts/serve.sh
python scripts/submissions/run_easi_eval.py --model SenseNova-U1-8B-MoT-Local --benchmarks blink ...
```

`config/sensenova_models.py` の dict を編集することで、自前のホストや別ポートの U1 デプロイにも差し替え可能。
`lb.py` は DP>1 構成時の least-in-flight ロードバランサとして同梱されています。

### 9.2 evaluation/gen (画像生成)

`evaluation/gen/<bench>/` が `gen_images_*.py` (生成) と `eval_images_*.py` (Judge) のペアを持ち、
`run_*.sh` で 2 段を直列実行する規約。対応ベンチマーク:

| ベンチマーク | 内容 |
| :--- | :--- |
| **BizGenEval** | ビジネス / インフォグラフィック志向プロンプト。VLM Judge (Gemini 3 Pro 既定) |
| **IGenBench** | 汎用 T2I の質問回答型評価 |
| **LongText** | 長文レンダリング (英 / 中) |
| **CVTG-2K** | 複雑な視覚テキスト生成。OCR + Style 分離評価 |
| **TIIF-Bench** | テキスト-画像インストラクション追従。次元別サマリ生成 |

### 9.3 evaluation/interleave

`BabyVision`, `OpenING`, `Realunify`, `Unimmmu` の 4 つの交互生成ベンチを格納。
`evaluation/docs/interleaved.md` に再現手順がまとまっています。

### 9.4 evaluation/understanding

`neo-evalscope` ベースの軽量評価エントリポイント (`es.py` + `config.yaml`)。

---

## 10. 補助ユーティリティ (`src/sensenova_u1/utils`)

| ファイル | 主な API | 用途 |
| :--- | :--- | :--- |
| `param_count.py` | `ModelParamInspector`, `build_rules`, `format_param_count` | チェックポイントを名前ベースで分類して集計 |
| `profiler.py` | `InferenceProfiler` | CLI スクリプトに `--profile` を追加するための軽量計測ラッパ |
| `lora.py` | `load_and_merge_lora_weight_from_safetensors` | 8-step LoRA を実行時に基本重みへマージ |
| `comparison.py` | `save_compare` | 編集前後など比較画像の生成 (`--compare`) |

### 10.1 互換性チェック

`sensenova_u1.check_checkpoint_compatibility(config)` はチェックポイントの
`config.json` に書き込まれた `sensenova_u1_min_version` をパッケージ実装と比較し、
必要な場合 `RuntimeError` を発生させて自動アップグレードを促します。
`examples/*/inference.py` ではモデル読み込み直後に必ず呼び出されます。

---

## 11. 既知の制約と改善余地

`README.md` の `Ongoing Improvements` セクションを実装観点で補足すると次のとおりです。

| 項目 | 現状の制約 | 関連実装 |
| :--- | :--- | :--- |
| Visual Understanding | コンテキスト最大 32K トークン | `NEOVisionConfig.max_position_embeddings_vision`, Qwen3 設定 |
| 人物生成 | 微細な体勢・複雑な相互作用で破綻しやすい | `t2i_generate` の `noise_scale`, `cfg_norm` 調整で部分緩和 |
| テキスト描画 | 誤綴り・歪み。プロンプト依存性が高い | `prompt_enhance` の Infographic テンプレート使用を推奨 |
| Interleaved Generation | T2I 専用 RL の効果が薄く、SFT 同等水準 | `interleave_gen` 自体は実装済み、評価は β 扱い |

---

## 12. 関連ドキュメント / 参考実装

- `README.md`, `README_CN.md` — プロジェクト概要、Showcase、ベンチマーク図
- `docs/installation.md` — Python 3.11 / torch 2.8 / cu128 で `uv sync` する手順
- `docs/parameter_breakdown.md` — `inspect_model_params.py` の出力解説
- `docs/inference_infra.md` — LightLLM + LightX2V の設計とベンチ
- `docs/deployment.md` — Docker 起動コマンド、separate / colocate モード、量子化プロファイル
- `docs/prompt_enhancement.md` — プロンプト拡張バックエンドの比較表
- `docs/base_vs_distill.md` — 100 NFE 基本モデル vs 8 NFE LoRA / preview の比較ギャラリー
- `docs/showcases.md` — 大量の生成サンプル (T2I, 編集, Interleave, VQA, VLA)
- `evaluation/README.md` — ベンチマーク全体のエントリ
- `apps/comfyui/README.md` — ComfyUI ノードのインストールと使い方
- 外部リポジトリ:
  - [LightLLM](https://github.com/ModelTC/lightllm) — 理解パスの推論サーバ
  - [LightX2V](https://github.com/ModelTC/lightx2v) — 生成パスの推論サーバ
  - [WANDY666/flash-attention](https://github.com/WANDY666/flash-attention) — ハイブリッドマスク対応 FA3 派生
  - [SenseNova-Skills (OpenClaw)](https://github.com/OpenSenseNova/SenseNova-Skills) — エージェント統合用ラッパ

---

## 13. まとめ

SenseNova-U1 は **NEO-Unify** という設計思想のもと、

1. **VE/VAE を排した end-to-end のマルチモーダル Transformer**、
2. **理解と生成を分離した MoT 構成 + 共有テキスト I/O** によるパラメータ効率、
3. **テキスト causal × 画像セグメント** のハイブリッドマスクと FA3 最適化、
4. **LightLLM + LightX2V のディスアグリゲーション**による本番推論基盤、
5. **包括的な評価/プロンプト強化/ComfyUI 連携**のエコシステム

を一貫した形で提供している点が特徴的です。理解 8B + 生成 8B という相対的にコンパクトな規模で
SoTA クラスの結果を出している一方、長コンテキスト・人物詳細・テキストレンダリングなどの改善余地は
ロードマップに明示されており、今後 **学習コードと最終ウェイト + 技術レポート** の公開が予定されています。
