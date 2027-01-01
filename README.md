# robo-learning-lab

ロボット操作をシミュレーションで試し、同じ課題に対する VLA と RUA の挙動、失敗原因、実行費用を比較する。ローカル CPU で LIBERO-Spatial の黒いボウルを皿に移す課題を SmolVLA に実行させ、両カメラの動画と行動を確認できる。

タスクと進捗は [GitHub Issues](https://github.com/Shu-Yokosawa/robo-learning-lab/issues) で管理する。着手前に [作業ルール](AGENTS.md) と対象 Issue の完了条件を確認する。

## 開発環境を確認する

Linux、Git、Make、Python 3.12.3（`venv` を含む）を使用する。リポジトリ直下で実行する。

```sh
make check
```

`make check` は `.python-version` のバージョンを確認し、初回は `.venv` を作ってからテストを実行する。環境作成だけなら `make setup` を使う。開発ツールの依存は標準ライブラリのみで、パッケージのダウンロードやクラウドへの接続は行わない。シミュレータ用の依存関係は別環境で管理する。

### Issue 単位でモデル間の作業を引き継ぐ

上位モデルが `plan` に仕様と合格条件を残し、軽量モデルが `show` で確認する。軽量モデルは実装または修正後にテストを実行し、`record` で結果を記録する。以下は架空の Issue 9999 とモデル名を使った例。実際の作業では番号、モデル名、対象ファイル、実測値に置き換える。

```sh
.venv/bin/python tools/handoff.py plan 9999 --model planner \
  --goal '初期状態を再現する' --file src/lab/reset.py --file tests/test_reset.py \
  --accept '同じ ID で初期状態が一致し、make check が通る'
.venv/bin/python tools/handoff.py show 9999

# 初回のテストで失敗した場合
.venv/bin/python tools/handoff.py record 9999 --model worker \
  --failure test_reset:mismatch --result 'make check で初期状態の比較だけ失敗'

# 修正後に合格した場合
.venv/bin/python tools/handoff.py record 9999 --model worker \
  --pass --result 'make check 全件合格' --input-tokens 420 --output-tokens 95
```

| 出力の `next` | 次の担当と作業 |
| --- | --- |
| `implement` | 軽量モデルが計画に従って実装する |
| `fix` | 軽量モデルが失敗箇所を修正して再検証する |
| `review` | 修正を停止する。上位モデルが原因を調べ、`plan` で計画を改める |
| `done` | 受入条件と差分を確認し、GitHub Issue に検証結果を記録する |

同じ失敗には毎回同じ `--failure` ID を付ける。2 回連続で同じ失敗、または初回実装後の修正 2 回を使い切っても失敗した場合は `review` になる。この状態では `record` を拒否し、`show` も結果を表示して終了コード 1 を返す。自動処理では終了コードと `next` の両方を確認する。

トークン数は各回に使った分だけ入力する。不明な数は省略し、実測で 0 の場合だけ 0 を指定する。`usage` は計画変更前も含むモデル別の合計で、欠測があった項目は `null` になる。詳細は Git 管理外の `.local/handoffs/<番号>.jsonl` に保存する。別の端末に渡す場合は `show` の出力から必要な情報だけを共有する。

ツールはテスト結果の申告を記録する。テスト実行、モデルの選択・呼び出し、GitHub の更新は各担当が行う。1 件の Issue には一度に 1 人が記録する。

## LIBERO-Spatial を CPU で動かす

Ubuntu 24.04（x86_64）、Python 3.12.3、Mesa のソフトウェア描画に対応した EGL を使用する。初回は公開の Python パッケージと [LIBERO のシーン資産](https://huggingface.co/datasets/lerobot/libero-assets) を取得する。データセット全体や学習済みモデルのダウンロードは不要。開発用の `.venv` とシミュレータ用の `.venv-libero` は分離している。

```sh
make libero-setup
make libero-run
make libero-replay
.venv/bin/python src/lab/libero_run.py summary artifacts/libero/spatial-00
```

1. `libero-setup` で [固定版の依存関係](requirements/libero.txt) を導入し、対象タスクの資産を `.local/libero-assets/` に保存して SHA-256 を照合する。資産取得が途中で止まったら同じコマンドで再開できる。
2. `libero-run` で [タスク設定](experiments/libero_spatial_00.toml) の名前と初期状態 ID を照合し、グリッパーを開いた状態で手先を 8 ステップ移動する。これは動作確認用の固定行動で、ボウルの把持や配置を行うポリシーは後続の実験で扱う。成否には環境の `is_success` を使う。
3. `artifacts/libero/spatial-00/replay.html` をブラウザで開くと、同じディレクトリ内の正面・手首画像を手先位置や行動とともに再生できる。`result.json` に設定、版、初期画像と各ステップの画像のハッシュ、手先位置、行動、報酬、成否、終了理由が残る。
4. `libero-replay` は同じ初期状態に保存済みの行動を再入力し、各画像、手先位置、報酬、成否、終了理由を照合する。同一の実行環境を前提とした厳密な比較で、描画ドライバが異なる環境では画像に差が出ることがある。
5. `summary` には複数の出力ディレクトリを指定できる。集計にはシミュレータやネットワーク接続を使わない。

記録先は上書きしない。再度実行するときは `make libero-run RUN=artifacts/libero/trial-02` のように新しい出力先を指定し、再生時にも同じ `RUN` を渡す。出力先は Git 管理外の `artifacts/` 以下に置く。

行動は 7 次元で、各要素は −1 から 1 までの有限な数値に制限する。不正な行動は環境に渡さず `invalid_action` で停止する。時間制限はリセット開始から計測し、ステップの前後で判定する。処理中のネイティブ関数は強制中断しない。`timeout` や `invalid_action` ではそこまでの記録を保存して異常終了する。途中停止の分析には HTML と JSON を使う。

## Colab 無料枠で 1 試行を持ち帰る

[Colab でノートブックを開く](https://colab.research.google.com/github/Shu-Yokosawa/robo-learning-lab/blob/main/notebooks/libero_colab.ipynb) ・ [GitHub で内容を見る](notebooks/libero_colab.ipynb)

1. **接続前**にローカルの `.venv/bin/python tools/budget.py status` で当月の支出と未確定額を確認する。通常版 Colab の無料 CPU で、追加課金も有料ユニットの消費もないと確認できる場合だけ接続する。契約・残高・利用制限はノートブックから照合できない。判断できない場合はローカルで続ける。[Google の利用制限](https://research.google.com/colaboratory/faq.html) も参照。
2. CPU ランタイムを選び、最初のコードセルで確認後に `FREE-CPU` と入力する。ランタイム自体はセルの実行開始時に起動し得る。入力はセットアップ前の確認で、課金の承認には使わない。
3. 上から順に実行し、最後のセルで `libero-spatial-00.zip` を保存する。ダウンロード完了後にランタイムを切断・削除する。Drive、API キー、課金用のアカウント連携は不要。ノートブックは Git の固定コミットを取得し、一時ディレクトリに Python 3.12.3 と CPU 版の依存を導入する。
4. 手元の `.venv-libero` を用いてローカルに取り込む。初めての環境では先に `make libero-setup` を実行する。

```sh
.venv-libero/bin/python tools/colab_trial.py import ~/Downloads/libero-spatial-00.zip artifacts/libero/colab-01
```

画像の数と各画素のハッシュを確認してから、集計結果を出力し、ローカルのテンプレートで `artifacts/libero/colab-01/replay.html` を生成する。既存の出力先は上書きしない。別の試行では保存先を変更する。ブラウザのダウンロード先が異なる場合は ZIP のパスも調整する。

`runtime.json` の `setup_seconds` はコード取得から環境準備まで、`run_seconds` はシミュレータの起動から記録保存までの秒数。`peak_rss_mib` は Python 実行プロセスの最大常駐メモリ。GPU 名と搭載メモリは取得できる場合のみ記録する。今回の描画は CPU を使う。消費ユニットなど計測できない値は `null` とし、0 とは区別する。手元の試行は `source=local` で区別する。

## SmolVLA のオフライン推論（#6）

Linux のローカル CPU 上で、[学習済み SmolVLA](https://huggingface.co/lerobot/smolvla_libero) に保存済みの観測を 1 件渡す。初回セットアップ時にモデルの重み約 907 MB、正規化統計とトークナイザーを取得する。版は [取得元の指定](src/lab/smolvla.py) で固定し、[ハッシュ一覧](requirements/smolvla.sha256) で照合する。モデルは Git 管理外の `.local/smolvla/` に置く。

```sh
make smolvla-setup
make libero-run RUN=artifacts/libero/input-01
make smolvla-infer RUN=artifacts/libero/input-01 PREDICTION=artifacts/smolvla/prediction-01.json
```

推論には正面と手首の RGB 画像（各 3×256×256）、手先位置 3 値・軸角 3 値・グリッパー関節位置 2 値、英語のタスク指示を使う。初期フレーム以外は `.venv-libero/bin/python src/lab/smolvla.py infer artifacts/libero/input-01 --frame 1 --output artifacts/smolvla/frame-01.json` のように選ぶ。手先位置しかない旧記録や、#5 の固定版ノートブックで取得した記録は再生専用とし、新しい記録を作る。

推論中の Hub 接続は無効。配布元の前処理・後処理の結果を、統計値で計算した状態の正規化と行動の逆変換に照合する。`inference_seconds` はモデル読み込み後の行動選択と後処理にかかった秒数。7 次元の行動はそのまま保存し、環境へ送信しない。`in_action_bounds=false` の場合は `out_of_bounds_indices`（0 始まり）を確認する。

## SmolVLA の閉ループ制御（#6）

上の `make smolvla-setup` が済んでいれば、以下はローカル CPU と保存済みの重みだけで実行できる。初回は `COUNT=1` で配置 0 を試せる。固定 5 配置（ID 0〜4）の比較には次の手順を使う。再実行時は未使用の `LOOP` を指定する。

```sh
make smolvla-loop COUNT=5 LOOP=artifacts/smolvla/baseline
make smolvla-review LOOP=artifacts/smolvla/baseline
```

分割実行する場合は最初に `COUNT=1` で 1 件記録し、同じ出力先で `make smolvla-resume COUNT=5 LOOP=artifacts/smolvla/baseline` を実行する。`COUNT` は先頭から何件までを対象にするかを指定する（1〜5）。再開時は設定・版・モデルが一致する完了済み配置を飛ばし、開閉検査をやり直す。中断で `result.json` が残らなかった場合は、その `state-*` ディレクトリを出力先の外に退避してから再開する。その配置は初期状態からやり直す。

1. 別のシミュレータでアームの相対移動・回転をゼロにして、閉じる・目標維持・開くの順に各 8 ステップ動かす。指の関節位置の差を `probe.json` に保存する。開閉方向、ゼロ指令での目標維持、アーム入力範囲の検査に失敗したら推論前に停止する。
2. 各配置で行動キューと乱数状態を初期化する（seed 42）。毎ステップ最新の観測を渡し、配布設定の `select_action` が 10 ステップごとに行動列を再計算する。正面・手首画像、8 次元状態、指示文を使用する。ボウルと皿の位置は評価用にだけ保存する。
3. 逆正規化後の 7 次元出力を検査し、非有限値や次元違いは送信しない。robosuite 1.4.0 の `PandaGripper.format_action` に合わせ、負は −1（開く）、正は +1（閉じる）、ゼロは 0（直前の目標を維持）に変換する。初回の −1.0152 は −1 となる。先頭 6 軸はコントローラの `scale_action` と同じく各軸を [−1, 1] に制限する。これは検証した LIBERO 環境専用の変換。
4. LIBERO の `is_success`、環境終了、280 ステップ、900 秒のいずれかで打ち切る。時間はリセットから最終画像の保存までを測り、モデル読込と動画作成を除く。成功時はその場で止まるため、指を離した後の安定性は別途検証が必要。

`state-*/result.json` の `predictions` に変換前の値、`steps` に送信した行動と報酬、`frames` に初期観測と各行動後の観測が残る。`replay.html` では画像とグリッパー変換をコマ送りできる。`smolvla-review` は各行動の変換と各画像のハッシュを照合し、正面と手首を左右に並べた `rollout.mp4`（シミュレーション時間で 20 fps）を作る。再デコードしたフレーム数・時刻・画素差を検査し、`summary.json` に結果を保存する。再集計時は動画と集計を再生成する。

### CPU での比較基準

Intel N150 で同じタスクを各配置 1 回実行し、**5 件中 4 件で成功判定**を得た。完了した 5 試行の合計は 681.7 秒、各試行のクラウド費用は 0 円。持上げ量と水平距離はシミュレータ内の物体座標から算出した。

| 初期配置 | LIBERO 判定 | ステップ | 実行秒 | 最大持上げ量 (cm) | 終了時のボウルと皿の水平距離 (cm) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 成功 | 78 | 90.9 | 12.1 | 0.5 |
| 1 | 成功 | 83 | 101.4 | 12.3 | 0.9 |
| 2 | 上限到達 | 280 | 300.1 | 13.1 | 3.7 |
| 3 | 成功 | 81 | 99.2 | 10.6 | 1.6 |
| 4 | 成功 | 75 | 90.1 | 9.7 | 1.4 |

成功 4 件はいずれも指を閉じる指令のまま終了した。配置 2 では 39 ステップ目に指を閉じ、95 ステップ目に開いた時点でボウルと皿の水平距離が 3.8 cm あった。ボウルは皿の縁に残り、再配置できなかった。

配置 2 はプロセス中断後に最初から再実行し、中断前の画像 422 枚と一致した。中断分は集計から除いた。全 597 行動で変換前後のコントローラ出力が一致し、動画 602 フレームを照合した。配置 0 は保存行動を再入力して両カメラの全画像、状態、報酬、終了判定も再現できた。[検証記録は Issue #6](https://github.com/Shu-Yokosawa/robo-learning-lab/issues/6) に残している。

## RUA の操作と停止条件（#7）

`make libero-setup` の後、`make rua-mock MOCK_RUN=artifacts/rua/trial-01` で、模擬エージェントから実際の LIBERO シミュレータを操作する。モデル API は使用しない。エージェントにはタスク指示、正面と手首の画像、8 次元のロボット状態だけを渡す。物体の正解座標や環境の成功判定は渡さない。

| 指示例 | 処理 |
| --- | --- |
| `{"tool":"move","delta":[0,0.3,0,0,0,0]}` | グリッパー指令を維持し、正規化された相対移動・回転を 1 ステップ適用する |
| `{"tool":"gripper","command":"close"}` | `open` または `close` を 1 ステップ適用する |
| `{"tool":"retry"}` | 動作を送らず、直近の観測から再判断する。1 試行で 1 回まで |
| `{"tool":"finish"}` | 操作を終了する。課題の成功は環境が判定する |

模擬試行の上限は判断 10 回、環境への操作 8 回、リセット開始から 120 秒。不明なツール、余分な引数、型や範囲の違反、期限超過で停止する。モデル応答の前後で時間を確認し、遅れた指示は適用しない。呼び出し中の処理を強制中断する機能はない。

模擬試行の `mock.json` に判断履歴・再判断回数・実際の行動を保存し、`replay.html` で映像を確認できる。模擬試行とオフライン予測は成功率の集計対象外。出力先は再実行時に変更する。

### 配置 2 の復旧実験（#7、#8）

**配置 2 では SmolVLA の 99 操作に RUA の 8 操作を加え、107 ステップで成功した。** 同じ初期状態、seed 42、上限 280 ステップ・900 秒で比較した。最初の 99 操作と初期観測を含む 100 組の画像・状態は介入なしの試行と一致した。

| 方式 | 結果 | ステップ | 実行時間 | クラウド費用 |
| --- | --- | ---: | ---: | ---: |
| SmolVLA 単体 | 上限到達 | 280 | 300.1 秒 | 0 円 |
| SmolVLA から RUA に交代 | 成功 | 107 | 138.9 秒 | 0 円 |

1. SmolVLA を初期状態から再実行する。指の間隔が 16 mm 未満になってから 30 mm 以上に開くと、RUA に 1 回だけ制御を渡す。以前の行動列や物体座標、成功判定はエージェントに渡さない。
2. 手首画像の皿の赤い線とボウルの縁に円を当てはめる。検出できない場合や中心間の距離が 20 px 未満の場合は操作を終了する。[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) に重なりの有無を 1 回だけ質問し、Yes と No の次トークンのスコアを比較する。Yes の場合に指を閉じ直す。本試行では画像を含む入力 92 トークン、選択 1 トークン、判定 2.77 秒だった。
3. 以降は毎回画像のずれからルールで移動量を計算し、最大 10 判断で終了する。今回は閉じる操作 1 回と移動 7 回。補正方向とゲインはこの手首姿勢での予備試験をもとに設定した。保存画像の検査では 110 ステップ目に重なりを見落とした。配置 2 で調整・評価した事例で、RUA 単体の 5 配置比較や画像モデルの効果の切り分けは未実施。

#### ローカルで再現する

`make smolvla-setup` と #6 の配置 2 の記録が必要。記録がなければ `make smolvla-loop COUNT=3` で配置 0〜2 を作成する。初回の `rua-vision-setup` で公開モデル（重み約 513 MB）を取得し、[ハッシュ](requirements/rua.sha256)を確認する。以降の推論と再生はオフラインで行う。

```sh
make rua-vision-setup
make rua-recovery LOOP=artifacts/smolvla/loop-01 RECOVERY=artifacts/rua/recovery-01
make rua-release-check RECOVERY=artifacts/rua/recovery-01
```

`LOOP` は比較元の `state-2` を含むディレクトリ、`RECOVERY` は新しい試行の出力先。`comparison.json` に判定と操作履歴、`result.json` に全観測と行動、`rollout.mp4` と `replay.html` に動画と再生画面が残る。

`rua-release-check` は成功した行動と画像・状態を再現してから、評価とは別に物理シミュレーションを 42 ステップ続ける。指を開き、手先を約 11.3 cm 引き上げた。開放中に 3 ステップで成功判定が外れたが、最後の 20 ステップ（1 秒間）は連続で皿上にあると判定された。記録は `release/check.json` と `release/rollout.mp4` に保存する。

### 復旧処理を固定 5 配置で検証する

配置 2 で決めた開閉のしきい値、画像モデルへの質問、移動量の計算を全配置に適用する。毎回 SmolVLA の行動キュー、乱数状態、RUA の判断履歴を初期化する。比較元の記録は集計時にだけ読み込む。

上記のモデルを準備し、比較元の記録がなければ `make smolvla-loop COUNT=5` を実行する。次の例では同じ保存先を使い、配置を分けて実行している。`STATES` を省略すると 5 件すべてを実行する。既存の配置は上書きしない。

```sh
make rua-suite SUITE=artifacts/rua/suite-01 STATES="0 1 2"
make rua-suite SUITE=artifacts/rua/suite-01 STATES="3 4"
make rua-suite-review SUITE=artifacts/rua/suite-01 LOOP=artifacts/smolvla/loop-01
```

`summary.json` には、成功済みの配置に介入した件数と、成功が失敗に変わった件数を分けて記録する。RUA が移動せずに終了を選んだ場合も介入に含める。介入前の行動と観測は比較元と一致する必要があり、介入しなかった場合は終了まで照合する。各配置の `rollout.mp4` が本試行、`release/rollout.mp4` が成功判定後に続けた 42 ステップの検査。後者は本試行の成否・時間・操作数から除外する。

#### 固定 5 配置の結果

**SmolVLA 単体で成功した 4 件では RUA の呼び出しがなく、配置 2 だけを復旧して 5 件すべて成功した。** 介入条件を変えず、各配置で初期状態から推論し直した。

| 配置 | SmolVLA 単体 | 復旧処理あり | RUA 操作数 | 本試行の秒数 |
| --- | --- | --- | ---: | ---: |
| 0 | 成功 | 成功 | 0 | 92.6 |
| 1 | 成功 | 成功 | 0 | 100.5 |
| 2 | 上限到達 | 成功 | 8 | 117.8 |
| 3 | 成功 | 成功 | 0 | 100.6 |
| 4 | 成功 | 成功 | 0 | 90.3 |

SmolVLA の出力 416 件は変換前の値、行動、観測とも比較元と一致した。配置 2 の 99 操作後にだけ SmolVLM を 1 回呼び出し、入力 92 トークン、選択 1 トークン、判定 2.69 秒で介入した。8 操作で復旧し、前回の単独試験と全 107 操作・108 組の観測が一致した。

合計は単体 597 ステップ・681.7 秒、復旧処理あり 424 ステップ・501.8 秒、どちらもクラウド費用は 0 円。配置 4 は中断後に最初からやり直し、途中までの画像 42 枚が一致した。中断分とモデル読込時間は集計から除いた。

5 件とも開放検査の最後の 20 ステップは連続で皿上にあった。元の成功例はすべて指が再び開く前に本試行が終了したため、RUA の介入条件に達しなかった。配置 2 は調整に使った配置でもあり、未使用の配置での有効性や RUA 単体の成功率は未検証。

## 最初の問い

**皿と小鉢の間の黒いボウルを皿に移せるか。つかみ損ねたとき、画像を見てやり直す判断で成功は増えるか。**

[LIBERO-Spatial の先頭タスク](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py) を使う。タスク順の違いに備えて、起動時にタスク名も照合する。最初はシミュレーションに限り、実機は別段階とする。

| 比較する方式 | 観測から行動まで | 調べたいこと |
| --- | --- | --- |
| VLA（Vision-Language-Action） | 画像・指示・ロボット状態から [学習済み SmolVLA](https://huggingface.co/lerobot/smolvla_libero) が短い行動列を出し、再観測する | どの段階で失敗するか |
| RUA（Robot-Use Agent） | 視覚言語モデルが観測を見て、許可された移動・開閉などの操作を選び、結果を見て次を決める | 指示の解釈、操作選択、復旧に何回の判断が要るか |
| RUA ＋ VLA | RUA が VLA の実行・中断・再試行・終了を選ぶ。まず元のタスク指示のまま呼ぶ | 同一 VLA への介入で成功率と費用がどう変わるか |

## 実施順と完了条件

| 段階 | 実施内容 | 次へ進む条件 |
| --- | --- | --- |
| 1. ローカルで再現 | Python 環境を分離し、[LeRobot の LIBERO 連携](https://huggingface.co/docs/lerobot/libero) で 1 環境だけ起動。初期状態を固定し、描画、数ステップの操作、終了を試す | 同じ初期状態を再読込でき、画像・行動・環境の成功判定・終了理由が残る。タイムアウトもテストする |
| 2. VLA を動かす | 保存した観測 1 件で入出力と正規化を確認。ローカル CPU でシミュレータと推論を同居させる | 固定 5 配置の成否、所要時間、費用を記録し、動画と行動から失敗箇所を確認できる |
| 3. RUA を比較 | 保存済みの観測と模擬応答で制限・再試行を検証。次に小型の画像対応モデルで閉ループを回す | 同じ初期配置 5 件で VLA と RUA の結果を並べる。模擬応答は集計から除く |
| 4. 一点だけ改善 | 失敗の多い場面で RUA による VLA 再試行を 1 回まで許す。余力があれば少数デモで模倣学習や追加学習も別実験にする | 介入なしと同じ総ステップ上限で比較し、救えた失敗と増えた費用を示す。学習時は評価用配置を分ける |
| 5. RoboDojo に展開 | [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) と XPolicyLab を別環境で固定。対応する双腕用ポリシーを選び、Isaac Sim、ドライバ、空き容量、VRAM、準備を含む費用を事前確認 | 予算内かつ対応 GPU を利用できる場合に限り、[公式 smoke](https://robodojo-benchmark.com/doc/usage/quick-evaluation/) を 1 タスクに絞り、結果 JSON とタスク成否を別々に確認する |

初月の目標は段階 1〜3。手元は Ubuntu 24.04、Intel N150、メモリ約 15 GiB、空き約 134 GiB。ローカルでは CPU 描画を試し、重い場合は記録の再生とテストを担当する。Colab で描画できない場合は保存済み観測の推論までとし、閉ループの成功率には含めない。

RUA は [uni-robot-agent の RoboUse 連携](https://github.com/Open-RUA/uni-robot-agent/blob/main/scripts/robouse/README.md) も候補。LIBERO 用に独立した実行環境を用意する構成のため、最初の比較では同じ初期状態、観測、時間制限を使えるよう LeRobot 上に操作 API を実装した。RoboDojo へは記録・検証の仕組みを移し、カメラや行動空間、重みの互換性は別途確認する。

## 月 3,000 円を守る運用

**予算内でも、費用が発生し得る操作には実行前にユーザーの明示的な承認が必要。** 無料で済むか確認できないときも、実行を止めて見積もりと停止方法を提示する。

予算は日本時間の暦月ごとに、このプロジェクトで新たに支払うクラウド GPU、保存・通信、追加のモデル API の合計と仮定する。既存の固定契約は除く。

- **標準はローカルと通常版 Google Colab 無料枠。** 必要な月だけ、税込の円建て支払総額を確定できる Colab の買い切りユニットを月合計 2,500 円以内で手動購入する案。500 円は予備。月額契約、自動補充、追加の従量課金 API は使わない。金額を確定できなければ購入しない。
- 購入前に当月の支払額と未確定分を台帳で確認し、購入月に全額を計上する。GPU 時間の見積もりには実測したユニット消費を使い、購入額と二重計上しない。残高不足ならローカルに戻る。[Colab FAQ](https://research.google.com/colaboratory/faq.html) の通り GPU の種類・空き・連続稼働は保証されない。ノートブックから対話的に実行し、試行ごとに結果を退避する。
- **厳守中は Compute Engine の従量課金を無効のままにする。** [予算通知](https://docs.cloud.google.com/billing/docs/how-to/budgets) には遅延があり、[支出上限機能](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps) でも稼働中の計算・保存リソースに課金が続き得る。RoboDojo の要件が合わなければ、その月は起動せず、設定検証とログ解析まで進める。

### ローカル台帳で承認と残高を確認する

`tools/budget.py` は Git 管理外の `.local/ledger.sqlite3` を使う。クラウドへの接続、購入、ジョブ起動は行わない。プロジェクトで使う台帳を 1 つに決め、別の作業コピーで新規作成しない。

```sh
# 新規運用の初回のみ。既存の支出・予約がないことを確認してから実行する
.venv/bin/python tools/budget.py init

# 承認を求める前と実行直前に確認する
.venv/bin/python tools/budget.py status
```

- 当月残額は 3,000 円から確定額と未確定の予約上限額を引いた金額。買い切りの購入にはさらに月 2,500 円の制限がある。`pending_operations` には前月以前の未確定分も表示する。計上月は実行直前に予約した日本時間の月で固定する。月をまたぐ実行は分割して改めて承認を取る。
- **ユーザーの明示承認を得てから**、操作ごとに一意の ID と承認記録の参照 ID を使って最大額を確保する。`--approval` は手動で記録する参照先。ツールは承認の真正性や外部の請求を照合しない。未承認、上限不明、台帳の欠損・不整合、コマンド失敗時は実行を止める。台帳を紛失したら再初期化せず、記録を復元して照合する。
- 予約後のタイムアウトや中断でも最大額を残す。実額確認後に一度だけ `settle` する。無課金を確認できた場合のみ 0 円で確定する。予約額を超えた請求も実額で記録でき、超過分は `overrun_yen` に表示される。超過時は以後の実行を止めて原因を調べる。

以下は架空の購入と消費の記録例。実台帳にサンプルを登録しないこと。金額は税込円、ユニットは購入・消費で同じ整数単位を使う。端数は小さい単位に換算する。

```sh
# 10 単位の購入を承認された場合
.venv/bin/python tools/budget.py reserve pack1 --kind purchase --max-yen 2000 --units 10 --approval ref1
.venv/bin/python tools/budget.py settle pack1 --actual-yen 1980

# 別途承認された 2 単位の使用分を先に差し引く
.venv/bin/python tools/budget.py reserve job1 --kind consume --max-yen 0 --units 2 --purchase-id pack1 --approval ref2
.venv/bin/python tools/budget.py status --purchase-id pack1
```

この例で確定額は 1,980 円、月の残額は 1,020 円、購入分の残りは 8 単位。`consume` は追加費用が 0 円と確認できた場合に限り、指定した単位数を即時に差し引く。失敗時も自動で戻さない。実際の残量・有効期限を提供元で確認し、不足時は停止する。その他の確定上限がある支出は `--kind charge` で予約し、購入と同様に精算する。

### 将来、従量課金を許容した場合の比較用試算

[Google Cloud 公式料金表](https://cloud.google.com/products/compute/pricing/accelerator-optimized) の Iowa、L4 1 枚、g2-standard-4 は約 0.7068 USD/時。仮に 160 円/USD なら約 113 円/時、10 時間で約 1,131 円。税、ディスク、通信等は別。RoboDojo がこのマシンで動くかは未検証。

専用プロジェクトで 1 台に限定し、起動前に最大実行時間分と付随費用を予約計上する。料金・残高不明時は起動を拒否。初回は [VM 側の時間制限と自動削除](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime) を 30 分で設定し、ディスクも自動削除、再起動・自動再投入なし。終了後に残存リソースを照合する。これらは超過リスクを下げる対策で、請求額を保証できない。

## 2 つのループを分ける

### ロボットの実行と評価

観測 → 行動の提案 → 型・範囲・残り時間の検査 → シミュレータで実行 → 再観測 → 環境による成否判定。異常値や上限超過で停止。モデルには任意コードやクラウド操作を許可しない。

- 同じ初期状態 ID、指示、カメラ、総ステップ上限、制限時間を使う。正解の物体座標や成功判定は評価側に隔離する。追加の深度画像などを使った試行は別集計。
- 各試行にコード・モデルの版、設定、乱数シード、初期状態 ID、観測と行動の記録、動画、終了理由、時間、トークン、消費ユニットを保存する。大きな成果物は Git 管理外に置く。
- 5 件中の初回成功数、再試行込み成功数、時間切れ、判断回数、所要時間、費用を並べる。環境エラーは別記する。5 件は動作確認用で、方式の優劣は断定しない。

### 開発と検証

| 担当 | 入力と仕事 | 呼び出しの目安 |
| --- | --- | --- |
| 上位モデル | 目標・制約から設計、変更範囲、受入テストを決める | 節目の計画、設計変更、原因不明の失敗時 |
| 軽量モデル | 1 課題の仕様と関係ファイルだけを読み、実装・テスト・修正 | 通常の開発。修正は 2 回まで |
| スクリプト | 型・単体テスト、記録の再生、予算チェック、結果の集計 | 毎回。合否は機械的に決める |

同じ失敗が 2 回続いたら自動修正を止め、差分・短い失敗ログ・試したことだけを上位モデルへ戻す。全履歴や動画を毎回送らない。モデル別に入出力トークンと合格までの回数を記録し、節約効果を確認する。自動切替が使えない環境では同じ仕様書を別セッションに引き渡す。課金操作は開発ループの権限から外す。

## 最初の実装単位

1. `experiments/libero_spatial_00.yaml` にタスク名、初期状態 ID、試行上限、時間制限、使用モデルを定義する。
2. `src/lab/` に環境、ポリシー、実行・記録、予算チェックを分けて配置する。`tests/` で異常行動、時間切れ、予算不足、月替わりを検証する。
3. `notebooks/libero_colab.ipynb` から同じ実行処理を呼ぶ。最初の受入条件は、追加課金なしで 1 試行の画像と結果 JSON を保存し、ローカルで集計できること。
