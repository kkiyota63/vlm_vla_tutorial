# VLM Tutorial — CLIP から LLaVA、OpenVLA まで

CLIP（対照学習）から始めて、LLaVA（Vision-Language Model）、OpenVLA（Vision-Language-Action Model）まで、
「画像を言語と同じ土俵で扱う」モデルの系譜を、実際に動かしながら学ぶチュートリアルです。

教材はノートブック 1 つ（[vlm_tutorial.ipynb](vlm_tutorial.ipynb)）にまとまっています。

## 学習マップ

| Part | テーマ | 使用モデル | 必要 VRAM |
|---|---|---|---|
| 1 | **CLIP**: 対照学習・画像とテキストの共有埋め込み空間 | `openai/clip-vit-base-patch32` (151M) | 〜1GB |
| 2 | **LLaVA**: CLIP の「目」を LLM につないだ VLM | `llava-hf/llava-1.5-7b-hf` (4bit 量子化) | 〜5GB |
| 3 | **OpenVLA**: VLM から行動を出力する VLA | `openvla/openvla-7b` (4bit 量子化) | 〜8GB |

- 各 Part の最後で GPU メモリを解放するため、上から順に実行すれば 16GB クラスの GPU でも動きます
- Part 3 の OpenVLA が古い `transformers==4.40.1` を要求するため、冒頭のインストールセルで
  **全体をこのバージョンに固定** しています（Part 1・2 もこのバージョンで動く書き方にしてあります）

### 各 Part で学ぶこと

- **Part 1 — CLIP**: InfoNCE による対照学習、ゼロショット分類、類似度行列とモダリティギャップの可視化、
  ViT が画像を「トークン列」として扱う仕組み
- **Part 2 — LLaVA**: Vision Encoder + Projector + LLM という VLM の基本構造、4bit 量子化での推論、
  画像が 576 個の視覚トークンになって LLM に入る過程のテンソル観察、2 段階学習、得意・不得意の実験
- **Part 3 — OpenVLA**: VLA の問題設定、SigLIP + DINOv2 の 2 系統 Vision Encoder、
  連続値の行動を LLM の語彙にエンコードする「行動トークン化」、
  BridgeData の実画像での行動予測とデトークン化の手動再現

## 実行方法

### A. Colab ローカルランタイム（推奨: RTX 3090 など CUDA GPU 搭載機で実行）

Google 公式の Colab ランタイムイメージを Docker で起動し、Colab の UI から接続します。
`!pip install` は **すべてコンテナ内** に入るため、ホストマシンの環境は一切汚れません。
Dockerfile を書く必要はありません（ビルド済みイメージをそのまま使います）。

```bash
# GPU マシン側で実行（要: Docker + NVIDIA Container Toolkit）
docker compose up
```

1. 起動ログに表示される `http://127.0.0.1:9000/?token=...` の URL をコピー
2. Colab で `vlm_tutorial.ipynb` を開き、右上の「接続 → ローカルランタイムに接続」に URL を貼り付け
3. 上から順にセルを実行（冒頭のインストールセルを必ず最初に実行すること）

- HuggingFace のモデルキャッシュは Docker ボリューム `hf-cache` に永続化されるため、
  コンテナを作り直してもモデルの再ダウンロードは不要です
- コンテナは使い捨てです。`docker compose down` で停止、`docker compose down -v` でキャッシュごと削除
- リモートの GPU マシンに SSH で入る場合は、`ssh -L 9000:127.0.0.1:9000 <GPUマシン>` で
  ポートフォワードすれば手元のブラウザの Colab から接続できます
- compose を使わない場合の同等コマンド:
  `docker run --gpus=all -p 127.0.0.1:9000:8080 us-docker.pkg.dev/colab-images/public/runtime`

### B. Google Colab（クラウド）で実行

1. [Google Colab](https://colab.research.google.com/) を開き、「ノートブックをアップロード」から
   `vlm_tutorial.ipynb` を選択
2. メニューの「ランタイム → ランタイムのタイプを変更」で GPU（T4 など）を選択
3. 上から順にセルを実行

### 注意事項

- **冒頭のインストールセルは、ランタイム起動直後・他のセルより先に** 実行してください
  （`transformers` と `numpy` のバージョンを固定するため、import 後の変更は反映されません）
- Part 2・3 の初回実行はモデルのダウンロード（各 4〜15GB）に数分かかります
- 4bit 量子化（bitsandbytes）には CUDA GPU が必要です（macOS では動きません）

## 参考文献

- CLIP: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021)
- LLaVA: [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (2023) / [Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)](https://arxiv.org/abs/2310.03744) (2023)
- OpenVLA: [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) (2024)
- BridgeData V2: https://rail-berkeley.github.io/bridgedata/
- Open X-Embodiment: https://robotics-transformer-x.github.io/
