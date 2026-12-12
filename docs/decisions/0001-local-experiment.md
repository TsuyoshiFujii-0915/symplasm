# 最初の部分実行の対象

状態　採用（同一ホストでの診断実験）

## 決定

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) の配布重みをそのまま分割する。全体版には Transformers の LlamaForCausalLM を使い、部分版には PyTorch の演算で必要なブロックだけを実装する。初回は両経路を FP32 で比較する。

## 理由

先に計算境界と状態更新の検査を独立に試すため、通常の Attention だけで構成された学習済みモデルを選んだ。配布テンソルを直接使えるため、変換や量子化の誤差を持ち込まずに済む。全体版の実装と部分版の実装を分けることで、同じ部分実行の不具合を対照側で見落とすリスクを減らす。

[Qwen の設定](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) には linear_attention と full_attention の両方がある。[llama.cpp RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) のデバイス分配だけでは独立した部分ローダーの検証にならない。両候補の採否は保留する。今回の検査では再帰状態、量子化、巨大モデルでの容量拡張は評価できない。対象を変更するときは全体版の参照値を取り直す。
