# VLM Tutorial — CLIP から LLaVA、OpenVLA まで

CLIP（対照学習）から始めて、LLaVA（Vision-Language Model）、OpenVLA（Vision-Language-Action Model）まで、
「画像を言語と同じ土俵で扱う」モデルの系譜を、実際に動かしながら学ぶノートブック教材です。

## 学習マップ

| # | ノートブック | テーマ | 使用モデル | 必要 VRAM | 推奨 GPU |
|---|---|---|---|---|---|
| 01 | [notebooks/01_clip.ipynb](notebooks/01_clip.ipynb) | 対照学習・画像とテキストの共有埋め込み空間 | `openai/clip-vit-base-patch32` (151M) | 〜1GB | CPU でも可 |
| 02 | [notebooks/02_llava.ipynb](notebooks/02_llava.ipynb) | CLIP の「目」を LLM につないだ VLM | `llava-hf/llava-1.5-7b-hf` (4bit 量子化) | 〜5GB | T4 で OK |
| 03 | [notebooks/03_openvla.ipynb](notebooks/03_openvla.ipynb) | VLM から行動を出力する VLA | `openvla/openvla-7b` (4bit 量子化) | 〜8GB | A100 / L4 推奨（T4 も可、ただし遅い） |

### 各ノートブックで学ぶこと

- **01 CLIP**: InfoNCE による対照学習、ゼロショット分類、類似度行列とモダリティギャップの可視化、
  ViT が画像を「トークン列」として扱う仕組み
- **02 LLaVA**: Vision Encoder + Projector + LLM という VLM の基本構造、4bit 量子化での推論、
  画像が 576 個の視覚トークンになって LLM に入る過程のテンソル観察、2 段階学習、得意・不得意の実験
- **03 OpenVLA**: VLA の問題設定、SigLIP + DINOv2 の 2 系統 Vision Encoder、
  連続値の行動を LLM の語彙にエンコードする「行動トークン化」、
  BridgeData の実画像での行動予測とデトークン化の手動再現

## 実行方法（Google Colab 推奨）

1. [Google Colab](https://colab.research.google.com/) を開き、「ノートブックをアップロード」から `.ipynb` を選択
2. メニューの「ランタイム → ランタイムのタイプを変更」で GPU（T4 など）を選択
3. 上から順にセルを実行

### 注意事項

- **01 → 02 → 03 の順** に進んでください。後のノートブックは前の内容を前提にしています
- **03 は必ず新しいランタイムで実行** してください。OpenVLA が要求する古い `transformers==4.40.1`
  にバージョンを固定するため、02 と同じランタイムでは競合します
- 02・03 の初回実行はモデルのダウンロード（各 4〜15GB）に数分かかります
- ローカル実行は 01 のみ現実的です（02・03 は CUDA GPU + bitsandbytes が必要）

## 参考文献

- CLIP: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021)
- LLaVA: [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (2023) / [Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)](https://arxiv.org/abs/2310.03744) (2023)
- OpenVLA: [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) (2024)
- BridgeData V2: https://rail-berkeley.github.io/bridgedata/
- Open X-Embodiment: https://robotics-transformer-x.github.io/
