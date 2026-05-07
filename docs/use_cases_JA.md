# SenseNova-U1 ユースケース・事例集 (日本語版)

> 本ドキュメントは `examples/` 以下のサンプルコード (`t2i`, `editing`, `interleave`, `vqa`, `serving`)
> および `apps/comfyui/` の各ノード/ワークフロー/プロンプトテンプレートを精読し、
> SenseNova-U1 で **実際に動かせる典型的なユースケース** を網羅的にまとめたカタログです。
> 各ユースケースには
> - 適用シナリオ
> - 実行するスクリプトと CLI の例
> - 推奨パラメータ
> - サンプル JSONL の事例
>
> を可能な限り併記しているため、本ドキュメントを索引として該当ファイルを開けば、
> そのままコピー&貼り付けで再現できる構成にしてあります。

---

## 0. ユースケース全体マップ

```
SenseNova-U1
├── A. Visual Understanding / VQA               ── examples/vqa/
│    A-1 単一画像 QA
│    A-2 オブジェクトカウント
│    A-3 マルチモーダル推論
│    A-4 マルチターン対話
│    A-5 バッチ評価 (JSONL)
│
├── B. Text-to-Image (T2I)                       ── examples/t2i/
│    B-1 ポートレート / 風景 (一般)
│    B-2 テキストレンダリング (引用符内文字)
│    B-3 多解像度・多アスペクト比 (11 バケット)
│    B-4 推論モード (think) - 因果/化学/地理推論
│    B-5 プロンプト強化付き (Gemini/SenseNova/Claude/Kimi…)
│    B-6 高密度インフォグラフィック (35 種以上のスタイル)
│    B-7 8 ステップ蒸留モデル / LoRA 高速生成
│    B-8 バッチ生成 (JSONL)
│
├── C. Image Editing (it2i)                      ── examples/editing/
│    C-1 局所色変更 / オブジェクト操作
│    C-2 スタイル変換 (吉卜力 / アメコミ etc.)
│    C-3 テキスト書き換え
│    C-4 顔表情変更 / 人物入替
│    C-5 オブジェクト追加 / 削除
│    C-6 推論型編集 (時間/因果/物理/生物/数学/幾何)
│    C-7 マルチ参照画像編集
│    C-8 think モード + 比較画像
│
├── D. Interleaved Generation                    ── examples/interleave/
│    D-1 イラスト付きチュートリアル
│    D-2 物語・絵本生成
│    D-3 商品宣伝コピー (画像ローテーション)
│    D-4 旅行/グルメ日記 (画像入力 + テキスト)
│    D-5 プレゼン/スライド生成
│    D-6 物理/論理推論の段階画像化 (no-think 推論モード)
│
├── E. Serving (OpenAI-互換 HTTP API)           ── examples/serving/client.py
│    E-1 t2i (非ストリーム)
│    E-2 it2i (画像 + 編集指示)
│    E-3 interleave (SSE ストリーム)
│    E-4 vqa
│
└── F. ComfyUI 統合                               ── apps/comfyui/
     F-1 API ベース U1-Fast (`api_u1_fast_t2i.json`)
     F-2 ローカル T2I (`t2i.json`)
     F-3 ローカル編集 (`editing.json`)
     F-4 ローカル交互生成 (`interleave.json`)
     F-5 Prompt Builder ノード (Infographic 専門)
```

---

## A. Visual Understanding / VQA

実装: `examples/vqa/inference.py` → `model.chat(...)` (内部で `extract_feature` + `language_model.generate`)。

### 共通 CLI

| フラグ | デフォルト | 用途 |
| :--- | :--- | :--- |
| `--model_path` | 必須 | HF Hub ID もしくはローカルパス |
| `--max_new_tokens` | 1024 | 応答最大長 (8192 まで推奨) |
| `--do_sample` | 無効 (greedy) | サンプリング有効化 |
| `--temperature` / `--top_p` / `--top_k` | 0.7 / 0.9 / None | サンプリング詳細 |
| `--repetition_penalty` | None | 繰り返し抑制 |
| `--profile` | off | ロード/推論時間 + GPU メモリ計測 |
| `--attn_backend` | `auto` | `auto` / `flash` / `sdpa` |

### A-1. 単一画像 QA — メニューからの献立提案

```bash
python examples/vqa/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --image examples/vqa/data/images/menu.jpg \
  --question "My friend and I are dining together tonight. Looking at this menu, can you recommend a good combination of dishes for 2 people? We want a balanced meal — a mix of mains and maybe a starter or dessert. Budget-conscious but want to try the highlights." \
  --max_new_tokens 8192 \
  --do_sample --temperature 0.6 --top_p 0.95 --top_k 20 --repetition_penalty 1.05 \
  --output outputs/answer.txt --profile
```

長文応答が必要なメニュー / 説明書 / 商品ラベルなどの **生活実用 VQA** に向きます。

### A-2. オブジェクトカウント

`examples/vqa/data/samples.jsonl:2`
```json
{"id": "image2", "image": "./examples/vqa/data/images/image2.jpg", "question": "How many dogs are there in this image?"}
```

データセット規模で件数を集計したい場合や混雑検知の素朴な実装に使えます。

### A-3. マルチモーダル推論 (映画 / コンテキスト推論)

`examples/vqa/data/samples.jsonl:3`
```json
{"id": "image3", "image": "./examples/vqa/data/images/image3.jpg", "question": "Which pill do you choose?"}
```

`Matrix` 風の画像を見て **コンテキストを暗黙に補って** 答えるシナリオ。`--do_sample` で複数案を比較するのに有効。

### A-4. マルチターン対話

`SenseNovaU1VQA.answer(...)` は `history` を受け取り更新済み履歴を返します。Python から呼ぶ例:

```python
engine = SenseNovaU1VQA(model_path)
ans, hist = engine.answer(image_path, "What is in this image?")
ans, hist = engine.answer(image_path, "Where could that be photographed?", history=hist)
```

### A-5. バッチ評価 (JSONL → answers.jsonl)

```bash
python examples/vqa/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --jsonl examples/vqa/data/samples.jsonl \
  --output_dir outputs/vqa/ \
  --max_new_tokens 8192 --do_sample --temperature 0.6 --top_p 0.95 \
  --top_k 20 --repetition_penalty 1.05 --profile
```

`outputs/vqa/answers.jsonl` に `id`, `image`, `question`, `answer` の 1 行 1 サンプルで書き出されます。
EASI / VLMEvalKit 連携が不要な軽量 QA 評価ループに最適です。

---

## B. Text-to-Image (T2I)

実装: `examples/t2i/inference.py` → `model.t2i_generate(...)` (Flow Matching ベース)。

### 推奨デフォルト

```bash
--cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50
```

### サポート解像度バケット (`SUPPORTED_RESOLUTIONS`)

```
1:1 → 2048×2048    16:9 → 2720×1536    9:16 → 1536×2720
3:2 → 2496×1664    2:3 → 1664×2496     4:3 → 2368×1760    3:4 → 1760×2368
2:1 → 2880×1440    1:2 → 1440×2880     3:1 → 3456×1152    1:3 → 1152×3456
```

バケット外も入力可能だが、`_warn_if_unsupported` が警告を発し品質低下する旨が表示されます。

### B-1. 一般 T2I — ポートレート / 風景

`examples/t2i/data/samples.jsonl` には 15 件のサンプルが含まれます。代表例:

| シナリオ | プロンプト要約 | 解像度 |
| :--- | :--- | :--- |
| 高齢女性のポートレート | "Close portrait of an elderly woman by a farmhouse window..." | 1536×2720 |
| サーファーの寄りの顔 | "Tight portrait of a surfer with saltwater droplets..." | 2048×2048 |
| ストリートボクサー | "Documentary-style portrait of a street boxer..." | 2048×2048 |
| ラベンダー畑 | "Lavender fields stretching to the horizon..." | 2048×2048 |
| 灯台と荒れた海 | "Stormy seascape with waves crashing against a lighthouse..." | 2048×2048 |
| 桜のアーチ | "Cherry blossom trees arching over a temple stairway..." | 1536×2720 |

### B-2. テキストレンダリング (引用符 ⇒ 厳密に描画)

> プロンプト中の **`"..."` で囲んだ文字列が画像内に正確にレンダリング** される設計。

`samples.jsonl:2` (誕生日カード `"生日快乐"`)
`samples.jsonl:3` (ネオンサイン `"OPEN LATE"`)
`samples.jsonl:13` (カフェカップ `"SenseNova-U1"`)

`Any text in the image must be rendered exactly as written in quotation marks` という補助文を
プロンプト末尾に付けるのが定石です。

### B-3. 単発実行例

```bash
python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --prompt "A neon bar sign that clearly reads \"OPEN LATE\", dark interior, moody reflections" \
  --width 2720 --height 1536 \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --output outputs/neon.png --profile
```

### B-4. T2I 推論モード (think)

`--think` を付けると `<think>...</think>` ブロックを LLM が自己回帰生成し、
そのテキストを条件として Flow Matching ループに入ります。
`samples_reasoning.jsonl` には次のような推論を要する 5 例があります。

| 番号 | プロンプト | 推論内容 |
| :--- | :--- | :--- |
| 1 | "The playful craft that embodies Russian cultural charm" | "ロシア文化 ⇒ マトリョーシカ" の補完 |
| 2 | "A typical dish from the country where Naples is located" | "ナポリ ⇒ イタリア ⇒ ピザ" の連想 |
| 3 | "A gigantic bubble in the immediate foreground with a small town barely visible inside" | スケール感の合成 |
| 4 | "A chocolate bar left in direct sunlight" | "直射日光 ⇒ 溶ける" の物理推論 |
| 5 | "A solution of calcium carbonate reacting with acetic acid" | "CO₂ 発泡" の化学推論 |

実行例:

```bash
python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --prompt "A male peacock trying to attract a female" \
  --width 2048 --height 2048 \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --seed 42 \
  --think --print_think \
  --output outputs/peacock.png
```

`--print_think` で stdout に推論文を、`--think_output` (省略時は `<output>.think.txt`) にファイル保存。

バッチ実行も可能で `--think` か JSONL 内 `"think": true` でトリガーします。

```bash
python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --jsonl examples/t2i/data/samples_reasoning.jsonl \
  --output_dir outputs/ \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --seed 42 --think --print_think --profile
```

### B-5. プロンプト強化付き (`--enhance`)

短い入力を **強力な外部 LLM** で展開してから T2I に渡す経路。

事前準備 (`U1_ENHANCE_*` 環境変数 もしくは `.env`):

```bash
export U1_ENHANCE_API_KEY=sk-xxxxx
export U1_ENHANCE_BACKEND=chat_completions      # or anthropic
export U1_ENHANCE_ENDPOINT=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
export U1_ENHANCE_MODEL=gemini-3.1-pro
```

実行例:

```bash
python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --prompt "如何制作咖啡的教程" \
  --enhance --print_enhance \
  --output outputs/coffee_guide.png
```

推奨バックエンド (`docs/prompt_enhancement.md` より):

- **Gemini 3.1 Pro** — インフォグラフィック品質トップ (デフォルト)
- **SenseNova 6.7 Flash-Lite** — 中文での性価比に優れる
- **Anthropic Claude (Sonnet/Opus)** — タイポグラフィ規律が強い
- **Kimi 2.5 / Qwen3.6-Plus** — 中文の代替候補

### B-6. 高密度インフォグラフィック (`samples_infographic.jsonl`)

35 件のサンプルが収録され、極めて広いスタイル/トピックをカバーします。**長大プロンプトでフォント/アイコン/レイアウト**を細かく指定する設計が特徴。
代表的なテーマと採用スタイル:

| トピック | スタイル |
| :--- | :--- |
| ゲーム業界統計 (`GAMER_INTEL`) | レトロ Windows 95 / シンセウェーブ |
| 法令遵守 / 監査 (`Foundational Principles for Fund Management`) | コミックポップアート (POW! BANG!) |
| 理財商品の構造 (`理财产品配置机理`) | 生物医学 + フィンテック融合 |
| 労働紛争事件 (`Labor Contract Disputes`) | フラットイラスト + 三段構成 |
| 政策と科技革新 (`POLICIES AND PRACTICES`) | マウンテンクライム比喩 |
| 学歴 vs 能力 (`Academic Credentials vs Personal Core`) | アイスバーグメタファー |
| 韓式植毛医院 (`李明轩院长：韩式精微植发`) | 高級医療パンフ風 |
| 19 世紀工業火災 (`Sources d'incendies`) | セピア / 古地図風 |
| 8-bit ゲーム式プログラミング教材 (`ROBOT ARCADE LOGIC`) | レトロアーケード / pixel art |
| イスラム断食ガイド (`Islamic Fasting Practices`) | チョークボード手書き |
| アスファルト舗装と知能保全 | サイバーパンク + 4 象限グリッド |
| バロック美術館風オイルペイント | 金箔フレーム |
| 自動車制動システム解説 | 青図/Blueprint |
| 重機組立ライン生産統計 (フランス語) | 多言語コーポレート |

実行 (バッチ):

```bash
python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --jsonl examples/t2i/data/samples_infographic.jsonl \
  --output_dir outputs/ \
  --cfg_scale 4.0 --cfg_norm none --timestep_shift 3.0 --num_steps 50 \
  --profile
```

`--enhance` を併用するとさらに情報密度が上がるケースが多くあります。

### B-7. 8 ステップ高速版 (`SenseNova-U1-8B-MoT-LoRA-8step-V1.0`)

通常 50 ステップの代わりに **8 ステップ + CFG=1** で生成する蒸留 LoRA。
`docs/base_vs_distill.md` のベース vs LoRA 比較画像を伴うサンプル群と完全互換のフローです。

```bash
huggingface-cli download sensenova/SenseNova-U1-8B-MoT-LoRAs \
  --include "SenseNova-U1-8B-MoT-LoRA-8step-V1.0.safetensors" \
  --local-dir ./SenseNova/SenseNova-U1-8B-MoT-LoRAs/

python examples/t2i/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --lora_path SenseNova/SenseNova-U1-8B-MoT-LoRAs/SenseNova-U1-8B-MoT-LoRA-8step-V1.0.safetensors \
  --jsonl examples/t2i/data/samples.jsonl \
  --output_dir outputs/ \
  --cfg_scale 1.0 --cfg_norm none --timestep_shift 3.0 --num_steps 8 \
  --profile
```

### B-8. その他のフラグ

| フラグ | 用途 |
| :--- | :--- |
| `--cfg_norm {none,global,channel,cfg_zero_star}` | CFG 出力の再正規化方式。`global`/`channel` は条件側ノルムへ、`cfg_zero_star` は CFG-Zero* |
| `--cfg_interval LO HI` | CFG を有効化する時間範囲 (例: `0.0 0.6`) |
| `--timestep_shift` | 時間スケジューラのシフト係数 (3.0 既定) |
| `--seed` | 再現性 (CLI 既定 42、JSONL の `seed` フィールドで上書き可) |

---

## C. Image Editing (it2i)

実装: `examples/editing/inference.py` → `model.it2i_generate(...)`。
プロンプトに `<image>` プレースホルダーがない場合、入力枚数だけ自動的に先頭に挿入されます。

### 共通 CLI / パラメータ

| フラグ | デフォルト | メモ |
| :--- | :--- | :--- |
| `--cfg_scale` | 4.0 | テキストガイダンス強度 |
| `--img_cfg_scale` | 1.0 | 画像 CFG (1.0 = 無効) |
| `--cfg_norm {none,global,channel}` | `none` | T2I と異なり `cfg_zero_star` は非対応 |
| `--target_pixels` | 2048×2048 | 出力解像度の合計画素数 (auto モード時) |
| `--input_max_pixels` | `auto` | `auto` は 2 枚まで 2048², 3 枚以上は予算分割。整数 (例 1048576) も指定可 |
| `--do_resize` / `--no-do-resize` | True | 入力前のリサイズ有無 |
| `--width` / `--height` | None | 32 倍数で明示指定。両方 None なら最初の入力画像のアスペクトに合わせ自動 |
| `--think` | off | 推論モード (詳細は C-6) |
| `--compare` | off | 入力 + 出力 + プロンプトを 1 枚に並べた比較画像を保存 |

### C-1. 局所色変更 / 衣装

`examples/editing/data/samples.jsonl:1`
```json
{"image": "./examples/editing/data/images/1.webp", "prompt": "Change the jacket of the person on the left to bright yellow."}
```

実行:
```bash
python examples/editing/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --prompt "Change the jacket of the person on the left to bright yellow." \
  --image examples/editing/data/images/1.webp \
  --cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none \
  --timestep_shift 3.0 --num_steps 50 \
  --output outputs/edited.png --compare --profile
```

### C-2. スタイル変換 (吉卜力 / アメコミ)

| サンプル | 内容 |
| :--- | :--- |
| `samples.jsonl:3` | 在小狗头上放一个花环，并且把图片变为吉卜力风格。 |
| `samples.jsonl:5` | Turn the image into an American comic style. |

**多言語プロンプト** (中/英) を直接受け付けます。

### C-3. テキスト書き換え

`samples.jsonl:6`
```json
{"image": "./examples/editing/data/images/6.webp",
 "prompt": "Replace the text \"WARFIGHTER\" to \"BATTLEFIELD\" in the bold orange-red font."}
```

フォント色やスタイルも併せて指定するのが鉄板。看板/ラベル/ポスターの文字差し替えに有効。

### C-4. 顔表情変更 / 人物入れ替え

| サンプル | 内容 |
| :--- | :--- |
| `samples.jsonl:2` | Make the person in the image smile. |
| `samples.jsonl:8` | Replace the man with a woman. |

人物全体の置換まで一文で指示可能。

### C-5. オブジェクト追加 / 削除

| サンプル | 内容 |
| :--- | :--- |
| `samples.jsonl:4` | Add a bouquet of flowers. |
| `samples.jsonl:7` | Remove the person on the far right wearing a green skirt and a green top. |

`Remove the person ...` のように **対象を視覚特徴で限定** する指示が安定。

### C-6. 推論型編集 (Think Mode + 物理/生物/数学/時空間)

`samples_reasoning.jsonl` には推論能力を要する 7 件があり、`--think` を併用するのが推奨。

| カテゴリ | プロンプト |
| :--- | :--- |
| 時間推論 | "Draw what it will look like one hour later." (お茶が濃く濁る) |
| 因果推論 | "Draw what it will look like immediately after someone stands up from sitting on it for a long time." (ビーズソファに座圧痕) |
| 空間推論 | "Draw an image showing the side view of the provided traffic cone." |
| 物理 | "Change the water to high-concentration saltwater" (卵が浮く) |
| 生物 | "What the fruit looks like when ripe in the picture" (緑のバナナ → 黄色 + シュガースポット) |
| 異常検出 | "Correct the unreasonable part in the image." |
| 数学 | "Modify the matrix in the image to an upper triangular matrix" |

実行例:
```bash
python examples/editing/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --jsonl examples/editing/data/samples_reasoning.jsonl \
  --output_dir outputs/edit_reasoning/ \
  --cfg_scale 4.0 --img_cfg_scale 1.0 --cfg_norm none \
  --timestep_shift 3.0 --num_steps 50 --think --compare --profile
```

`<stem>_think.txt` に推論文、`<stem>_compare.png` に並列比較画像が保存されます。

### C-7. マルチ参照画像編集

JSONL 内の `image` を **配列** にすると複数枚を参照画像として扱えます。

```json
{"prompt": "Change the look of A to match B's outfit",
 "image": ["./refs/A.webp", "./refs/B.webp"]}
```

参照画像の合計画素予算は `--input_max_pixels auto` で自動分割されます (`2 × 2048² ÷ N` 程度)。

### C-8. 比較画像と think 出力

`--compare` を付けると `examples/editing/inference.py:save_compare()` が
`[input | input | output]` の横並び画像にプロンプト文字を重ね、`<stem>_compare.png` として保存します。
プレビュー無しで結果を素早く確認したい用途や、人間評価用フォルダの一括出力に向きます。

---

## D. Interleaved Generation (画像とテキストの交互出力)

実装: `examples/interleave/inference.py` → `model.interleave_gen(...)`。
**Think Mode** (`--think_mode` 既定 ON) が `<think>...<image1>...<image2>...</think>` の形で
中間画像を生成しながら推論し、最終回答を出力します。

### D-0. 解像度バケット

```
1:1 → 1536×1536    16:9 → 2048×1152    9:16 → 1152×2048
3:2 → 1888×1248    2:3 → 1248×1888     4:3 → 1760×1312    3:4 → 1312×1760
2:1 → 2144×1088    1:2 → 1088×2144     3:1 → 2592×864     1:3 → 864×2592
```

入力画像があるとき出力は最初の入力に合わせて `smart_resize` され、`--resolution` は無視されます。

### D-1. イラスト付きチュートリアル

```bash
python examples/interleave/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --prompt "I want to learn how to cook tomato and egg stir-fry. Please give me a beginner-friendly illustrated tutorial." \
  --resolution "16:9" \
  --output_dir outputs/interleave/text \
  --stem demo_text --profile
```

`outputs/interleave/text/demo_text.txt` (テキスト) と `demo_text_image_<i>.png` (各画像) が出力されます。

### D-2. 物語 / 絵本生成

`examples/interleave/data/samples.jsonl:3` (改編「マッチ売りの少女」, 中文)
```json
{"prompt": "讲一下经典童话《卖火柴的小女孩》，但这次请给出一个温暖的平行宇宙改编版图文绘本。在最后一次擦亮火柴时，出现的不是幻象，而是一只拥有魔法的驯鹿..."}
```

長文の物語プロンプト + 連続シーン画像生成に有効。

### D-3. 商品宣伝コピー

`samples.jsonl:1` ビーチフロントヴィラ (英)
```json
{"prompt": "Write a promotional copy for a beachfront villa. Interleave images of the villa's exterior, the infinity pool, and the ocean view from the master bedroom."}
```

`samples.jsonl:2` 香氛蜡烛 (中) — `多图` のみで複数製品ショットを自動展開。

### D-4. 旅行 / ペット日記 (画像入力 + テキスト)

`samples.jsonl:4`
```json
{"prompt": "<image>\nDesign some travel diaries for my chubby orange cat,he strolled through a fragrant flower shop, took a break amidst the ink-black clouds of Huangshan Mountain, and finally gazed at the deep blue of the submarine.",
 "image": ["./examples/interleave/data/images/image1.png"]}
```

`<image>` プレースホルダー = 入力画像の数だけ用意します。先頭画像のアスペクトが
出力解像度を決めます。

### D-5. プレゼンテーション / インパクトレポート

`samples.jsonl:6` のように **長文 + 専門用語の重い** プロンプトに対しても、内部スライド構造を組んでくれます (UX リサーチ × インパクト評価)。

### D-6. 推論モード — VBVR-Bench 系

`examples/interleave/data/samples_reasoning.jsonl` は **VBVR-Bench (Image)** 互換のデータで、
**no-think モード** で逐次フレームを生成します。

```bash
python examples/interleave/inference.py \
  --model_path SenseNova/SenseNova-U1-8B-MoT \
  --jsonl examples/interleave/data/samples_reasoning.jsonl \
  --image_root . \
  --output_dir outputs/interleave/reasoning \
  --no-think_mode --profile
```

代表的なタスク:

| カテゴリ | 内容 |
| :--- | :--- |
| 鍵-扉マッチング | "Find the Yellow key and then navigate to the matching Yellow door, showing the complete movement process step by step." |
| 物体追跡 | ピンク四角を青円真下まで水平移動。緑枠で追跡 |
| 球の捕食 (Ball Eating) | 黒球が小さい順に色球を食べていく動的計画 |
| 物体配置 | 2 物体をそれぞれの輪郭に最短経路で移動 |
| 減色混色 | 顔料色の白枠領域での合成色予測 |

「思考過程を画像で示せる」ユニークな用途で、教育・ロボット計画のデモにも応用可。

### D-7. 一括 / シェル起動 (`run.sh`)

`examples/interleave/run.sh` には 4 モードのテンプレが揃っています。

1. テキストのみ単発
2. テキスト + 画像単発
3. JSONL 一括
4. JSONL 推論モード一括 (no-think)

`MODEL_PATH` と `OUTPUT_DIR` を環境変数で渡して実行。

---

## E. OpenAI 互換 HTTP API (`examples/serving/client.py`)

LightLLM + LightX2V を `lightx2v/lightllm_lightx2v:20260407` Docker でデプロイし、
`OPENAI_API_BASE = http://0.0.0.0:8000/v1` を相手に CURL/HTTP で叩く参考実装です。

`--mode` で 4 種類のフローを切り替えられます。

| モード | 役割 |
| :--- | :--- |
| `t2i` | non-streaming, T2I |
| `it2i` | non-streaming, 入力画像 + 編集指示 |
| `interleave` | **SSE ストリーム** (`stream=True`) |
| `vqa` | 単純チャット (画像任意) |

### E-1. `t2i` 例

```bash
python examples/serving/client.py \
  --mode t2i \
  --prompt "A cozy coffee shop storefront with infographic style." \
  --aspect-ratio 16:9 --image-size 2K \
  --out-dir api_test_outputs/
```

Payload は OpenAI Chat Completions に **`modalities=["image"]`**, **`image_config`** (`aspect_ratio`, `image_size`, `seed`, `dynamic_resolution`, `height`, `width`), **`chat_template_kwargs.enable_thinking`** を追加した拡張仕様。
レスポンスは `choices[0].message.images[*].image_url.url` に **base64 data URL** で帰ります。

### E-2. `it2i` 例

```bash
python examples/serving/client.py \
  --mode it2i \
  --prompt "Replace the sky with starry night" \
  --image_path ./examples/editing/data/images/2.webp \
  --aspect-ratio 1:1 --image-size 2K
```

入力画像はクライアント側で **data URL に base64 エンコード** され、`messages[].content` に
`{"type": "image_url"}` として送信されます。

### E-3. `interleave` (SSE ストリーミング)

```bash
python examples/serving/client.py \
  --mode interleave \
  --prompt "Beach villa promo, interleave images of exterior / pool / sunset view" \
  --aspect-ratio 16:9 --image-size 2K
```

`text/event-stream` で `data: {...}\n\n` を逐次パースし、テキストチャンクは stdout に追記、
画像は `<timestamp>_interleave_stream_<i>.png` に都度保存します。Web UI / CLI チャット風 UX に向くフロー。

### E-4. `vqa`

```bash
python examples/serving/client.py \
  --mode vqa \
  --prompt "What is happening here?" \
  --image_path ./examples/vqa/data/images/image1.jpg
```

`modalities` 指定無しの最も素朴な OpenAI Chat 互換呼び出し。

### E-5. 共通 image_config

| キー | 説明 | 既定 |
| :--- | :--- | :--- |
| `aspect_ratio` | 1:1 / 16:9 / 9:16 / 3:2 / 2:3 / 4:3 / 3:4 / 1:2 / 2:1 / 1:3 / 3:1 | `16:9` |
| `image_size` | `1K` / `1.5K` / `2K` (バケット内の解像度プロファイル) | `2K` |
| `image_type` | `jpeg` / `png` / `webp` | `jpeg` |
| `seed` | 乱数シード | 42 |
| `dynamic_resolution` | True なら入力画像と同じ解像度に追随 | True |
| `height` / `width` | 明示指定。両方 > 0 で `dynamic_resolution=False` に切替 | -1 |

---

## F. ComfyUI 統合 (`apps/comfyui`)

`apps/comfyui/install.py` で ComfyUI の `custom_nodes/` にシンボリックリンクを張ると、
4 種類のサンプルワークフロー (`example_workflows/`) と関連ノードが利用可能になります。

### F-0. ノード一覧

| ノード名 | 種別 | 役割 |
| :--- | :--- | :--- |
| `SenseNova U1 Local Loader` | ローカル | HF/ローカルチェックポイントを読み込みハンドルを発行 |
| `SenseNova U1 Local Text to Image` | ローカル | `t2i_generate` を呼ぶ |
| `SenseNova U1 Local Image Edit` | ローカル | `it2i_generate` を呼ぶ |
| `SenseNova U1 Local Interleave` | ローカル | `interleave_gen` を呼ぶ |
| `SenseNova Interleave Preview` | ローカル | テキスト+画像の順序付き表示 (Web UI 拡張 `web/sensenova_interleave_preview.js`) |
| `SenseNova Image Generate` | API | U1-Fast クラウド T2I |
| `SenseNova Chat` / `Vision URL` / `Vision Image` | API | クラウド側マルチモーダル汎用 |
| `SenseNova Prompt Builder` | API | LLM ベース Prompt 整形 (テンプレ: `prompts/builder_prompt.txt`) |

### F-1. `api_u1_fast_t2i.json`

クラウド U1-Fast でインフォグラフィックを叩くためのワークフロー。
`SN_API_KEY` / `SN_BASE_URL` を環境変数 / `.env` で設定。
**SenseNova-Studio (`https://unify.light-ai.top/`) が裏で利用しているのと同一の API** に対応。

### F-2. `t2i.json`

ローカル T2I 用。`SenseNovaU1LocalLoader` →
`SenseNovaU1LocalTextToImage` (`u1_model` 入力) → `PreviewImage` の最小 3 ノード構成。
ワークフローを開いた直後は `widgets_values` の `model_path` が `sensenova/SenseNova-U1-8B-MoT` を指しているので、ローカルパスへ変えて使います。

### F-3. `editing.json`

`SenseNovaU1LocalImageEdit` を使い、入力画像 + 編集指示を渡す例。
`--no-do-resize` 相当のスイッチや `cfg_norm`, `target_pixels` などはノードのウィジェットから設定。

### F-4. `interleave.json`

`SenseNovaU1LocalInterleave` + `SenseNova Interleave Preview` の組み合わせ。
**Think Mode** がデフォルト ON で、思考と最終回答の中間画像も Preview ノード上で順番に確認できます。

### F-5. Prompt Builder ノード

`apps/comfyui/prompts/builder_prompt.txt` を **システムプロンプト** として使い、
ユーザーが投入した「ラフな日本語/中文/英語の主題」を 400〜600 語の **プロ仕様 Infographic Prompt** に変換するノード。

ポイント (テンプレからの抜粋):
- 引用符内の文字は **画像内描画される** ようプロンプト構築
- 16 進カラーコード禁止 (`#xxxx` 不可、`sage green` などのカラーネーム使用)
- アイコンは「what it is」を必ず明記 (`an icon` 等の汎用語禁止)
- 入力言語と出力言語の **言語パリティ** を厳守 (中/英/日 の混在禁止)
- `Style Description` / `Layout Structure` / カラーには引用符を使わない

PR 内の本ノードと **U1 本体の `--enhance` (`infographic_system.md`)** はテンプレが似ていますが、
ComfyUI 側はノード単独で再利用しやすいよう独立したテキストテンプレを持ちます。

---

## 7. クロスシナリオでの一覧表

### G-1. 入力モダリティと出力モダリティ

| ユースケース | 入力 | 出力 | API |
| :--- | :--- | :--- | :--- |
| VQA | 画像 + テキスト | テキスト | `chat` |
| T2I | テキスト | 画像 | `t2i_generate` |
| T2I (think) | テキスト | テキスト + 画像 (推論文 + 画像) | `t2i_generate(think_mode=True)` |
| Image Editing | 画像 + テキスト | 画像 | `it2i_generate` |
| Edit (think) | 画像 + テキスト | テキスト + 画像 | `it2i_generate(think_mode=True)` |
| Interleave | テキスト (任意で画像) | テキスト + 複数画像 | `interleave_gen` |
| API Streaming | OpenAI 互換 JSON | SSE (チャンク + 画像 data URL) | LightLLM + LightX2V |

### G-2. CFG・ステップ数の選択指針

| シナリオ | `cfg_scale` | `img_cfg_scale` | `num_steps` | 備考 |
| :--- | :--- | :--- | :--- | :--- |
| 一般 T2I | 4.0 | — | 50 | デフォルト |
| インフォグラフィック | 4.0 + `--enhance` | — | 50 | プロンプト整形必須 |
| 高速プレビュー | 1.0 | — | 8 | 8-step LoRA / preview |
| 編集 (テキスト主導) | 4.0 | 1.0 | 50 | デフォルト |
| 編集 (参照画像支配) | 3.0–4.0 | 2.0–4.0 | 50 | `img_cfg_scale > 1` で参照画像強化 |
| Interleave | 4.0 | 1.0 | 50 | T2I と同一 |
| 8 step Interleave | 1.0 | — | 8 | 蒸留時 |

### G-3. 推奨パッチ / アスペクト

| 用途 | アスペクト | 解像度 |
| :--- | :--- | :--- |
| 正方形ポートレート | 1:1 | 2048² |
| シネマティック | 16:9 / 9:16 | 2720×1536 / 1536×2720 |
| ポスター・スマホ | 9:16 / 1:2 | 1536×2720 / 1440×2880 |
| バナー / ヘッダ | 3:1 | 3456×1152 |
| 縦長文章 | 1:3 | 1152×3456 |

`smart_resize(factor=32)` が常に **32 倍数** にスナップし、`smart_resize(min_pixels, max_pixels)` で
最大画素を抑制します。Editing/Interleave の出力解像度は入力画像のアスペクトを尊重し、
`--target_pixels` (Editing) もしくは `--resolution` (Interleave) で総画素を制御します。

---

## H. クイックリファレンス: 試したいタスク × 1 行コマンド

```bash
# 写真風ポートレート
python examples/t2i/inference.py --model_path $M --prompt "Tight portrait of a surfer..." --output out.png

# テキスト看板 (引用符内厳密描画)
python examples/t2i/inference.py --model_path $M \
    --prompt 'A neon bar sign that clearly reads "OPEN LATE", dark interior, moody reflections' \
    --width 2720 --height 1536 --output out.png

# 推論型 T2I
python examples/t2i/inference.py --model_path $M \
    --prompt "A male peacock trying to attract a female" \
    --think --print_think --output out.png

# 高密度インフォグラフィック (プロンプト強化付き)
python examples/t2i/inference.py --model_path $M \
    --prompt "如何制作咖啡的教程" --enhance --print_enhance --output out.png

# 8 ステップ蒸留
python examples/t2i/inference.py --model_path $M \
    --lora_path ./LoRAs/SenseNova-U1-8B-MoT-LoRA-8step-V1.0.safetensors \
    --prompt "..." --cfg_scale 1.0 --num_steps 8 --output out.png

# 編集 (色・スタイル・テキスト)
python examples/editing/inference.py --model_path $M \
    --prompt "Change the jacket to bright yellow" \
    --image input.webp --compare --output out.png

# 推論型編集 (バナナの追熟)
python examples/editing/inference.py --model_path $M \
    --prompt "What the fruit looks like when ripe in the picture" \
    --image green_banana.jpg --think --compare --output out.png

# Interleave 料理チュートリアル
python examples/interleave/inference.py --model_path $M \
    --prompt "Tomato and egg stir-fry illustrated tutorial" \
    --resolution 16:9 --output_dir outs --stem cook

# Interleave 推論 (VBVR スタイル)
python examples/interleave/inference.py --model_path $M \
    --jsonl examples/interleave/data/samples_reasoning.jsonl \
    --no-think_mode --output_dir outs

# VQA 推奨デフォルト
python examples/vqa/inference.py --model_path $M \
    --image menu.jpg --question "Recommend dishes for 2..." \
    --do_sample --temperature 0.6 --top_p 0.95 --top_k 20

# OpenAI 互換 API (LightLLM + LightX2V)
python examples/serving/client.py --mode t2i \
    --prompt "Cozy coffee shop storefront infographic"
python examples/serving/client.py --mode interleave \
    --prompt "Make a quick travel diary for an orange cat in Kyoto"
```

---

## I. 既存ドキュメントとの索引

- 推論アーキテクチャと FA3 / Triton 比較 ⇒ [`docs/inference_infra.md`](./inference_infra.md)
- Docker / モード / 量子化 ⇒ [`docs/deployment.md`](./deployment.md)
- パラメータ内訳 (理解 ~8B + 生成 ~8B + 共有 1.25B) ⇒ [`docs/parameter_breakdown.md`](./parameter_breakdown.md)
- プロンプト強化バックエンド比較 ⇒ [`docs/prompt_enhancement.md`](./prompt_enhancement.md)
- 100 NFE vs 8 NFE ギャラリー ⇒ [`docs/base_vs_distill.md`](./base_vs_distill.md)
- 大量サンプルの最終画像 ⇒ [`docs/showcases.md`](./showcases.md)
- 評価フレームワーク (理解/生成/Interleave) ⇒ [`evaluation/README.md`](../evaluation/README.md)
- ComfyUI ノード一覧 ⇒ [`apps/comfyui/README.md`](../apps/comfyui/README.md)
- アーキテクチャ + コードフロー総括 ⇒ [`docs/technical_report_JA.md`](./technical_report_JA.md)
