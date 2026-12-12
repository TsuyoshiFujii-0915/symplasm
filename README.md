# Symplasm

学習済みの LLM を入出力・前半・後半に分割し、別プロセスで逐次推論した結果を全体版と比較する実験です。[計画](PLAN.md) のうち、現在は同一ホストでの部分実行（S1、S2）を検証できます。[初回の実験結果](docs/local-experiment.md) に条件と限界を記録しました。

## Mac で再現する

Python 3.12 と uv を使用します。以下はリポジトリのルートから実行してください。作成先は新しいパスを指定します。すでに準備済みの環境では検証以降を実行できます。

```sh
uv sync --locked --python 3.12
uv run --locked smp model prepare artifacts/source
uv run --locked smp model export artifacts/source artifacts/modules
uv run --locked smp reference artifacts/source artifacts/modules/client artifacts/reference
```

取得対象は [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) の固定リビジョンです。選定理由は [ADR 0001](docs/decisions/0001-local-experiment.md) を参照してください。取得した4ファイルと各モジュールの SHA-256 を照合します。全体版の参照値は CPU で一括計算し、評価用に別ディレクトリへ保存します。

### 検証

```sh
uv run --locked smp model verify artifacts/modules
uv run --locked python -m unittest discover -s tests -v
uv run --locked experiments/local.py artifacts/modules artifacts/reference "runs/local-$(date +%Y%m%d-%H%M%S)" --device mps
```

最後のコマンドで2ワーカーを起動し、数値比較、切断、各ワーカーの強制停止、新セッションの比較を行います。終了時にワーカーも停止します。出力先の `numerics.json` と `faults.json` を確認してください。失敗した場合は非ゼロで終了します。途中で中断した場合のレポート欠落は合格に含めません。CPU 実験は `--device cpu` を明示します。

### 文章生成

別々のターミナルで各ワーカーを起動し、両方の起動情報が表示されるまで待ちます。

```sh
uv run --locked smp worker serve artifacts/modules/a --role a --device mps --port 29161
```

```sh
uv run --locked smp worker serve artifacts/modules/b --role b --device mps --port 29162
```

3つ目のターミナルで実行します。最初のコマンドは標準入力から1行を受け取り、貪欲法で生成します。次のコマンドでは実行中のワーカーを停止せずに数値比較だけを行えます。

```sh
echo 'What is the capital of France?' | uv run --locked smp chat artifacts/modules/client --ports 29161 29162 --max-tokens 32
uv run --locked smp eval artifacts/modules/client artifacts/reference --ports 29161 29162 --report "runs/eval-$(date +%Y%m%d-%H%M%S).json"
```

各ワーカーは Ctrl+C で終了します。1接続を1セッションとし、同時利用は1件です。先頭の入力後は1トークンずつ計算し、入力と出力の合計は最大2,048トークンです。

### Metal の記録

```sh
MTL_CAPTURE_ENABLED=1 uv run --locked experiments/metal.py run artifacts/modules artifacts/reference "runs/trace-$(date +%Y%m%d-%H%M%S)"
```

固定した英語入力の初回計算だけを対象に、ワーカーごとの `.gputrace` と照合結果を出力します。初回の記録は合計約771 MiBでした。GPU バッファに重みや中間表現が含まれ得るため、トレースは外部に公開しないでください。

## 適用範囲

- クライアントがトークン化、埋め込み、最終正規化、語彙スコア計算、次トークン選択、復号を行います。埋め込みと出力には共有重みを使用します。
- ワーカーは各15ブロックの重みとセッション単位の KV キャッシュを保持します。クライアントが前半の出力を後半へ中継します。接続時にプロトコル版、モジュール識別子、指定デバイスを照合します。
- 通信は認証のないローカル実験用 TCP です。127.0.0.1 に限定し、外部へ公開しないでください。中間値から内容が推測される可能性があります。非機密データのみ使用してください。
- モジュールの検査は OS のアクセス制限を代替しません。ワーカーとクライアントは同じユーザーで実行されます。今回の結果からは、担当外ファイルへのアクセス拒否や外部 API への接続拒否は判定できません。
- `cuda` は実装上選択できます。A6000 上での実行と異種 GPU 間の数値比較は未検証です。
