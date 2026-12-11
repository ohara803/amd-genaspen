# Sirius AXPY 実験ログ

## 2026-12-10 Julia LULESH routing / Type2 / Type5再calibration

- 対象: Julia直接変換の通常18カーネルとLULESH 13コンポーネント
- 実行commit: `6324410ddf415b08bff0d6f3793baf975e72a464`
- 主修正commit: `8c5f22745866c624fef51f84fead664ac12c23aa`
- 最終Siriusジョブ: `54051.pbs`（mcrp、walltime 30分上限、SUCCESS）
- 結果: `results/julia_remaining_final_54051/`
- 実行ログ: `results/julia_remaining_final_54051.run.log`

### 修正内容

- LULESHのruntime routeをカーネル名ではなく、生成Aspenの
  `stride(sparse)`の有無から決定するよう変更した。
- Julia LULESH instructionには、直接的なaffine indexをregular、
  index/connectivity配列の値で別配列を参照する場合をsparseとする一般則だけを追加した。
  カーネル固有名、期待FLOP/MOP総数、固定問題サイズは追加していない。
- regular 5コンポーネントをType0、irregular 8コンポーネントをType7に分類し、
  Type7 runtimeは8件だけで符号付きshared minimax回帰を行った。
- Type2 runtimeはGH1と同じ4係数
  `mm_xl1`, `mm_xln`, `mm_xs`, `mem_xstream`だけを使用した。
- Type4/Type5 calibrationからnative C++予測式に存在しない境界offsetを除去した。

### モデル生成と採用監査

- 再生成ジョブ: `54039`--`54042`。`54039`--`54041`は一部モデルを保存して
  件数検証でFAILED、`54042`はSUCCESS。
- 単独再試行: `54046`（fb）、`54047`（境界条件）、`54048`（fill_sig）はSUCCESS。
- 13再生成モデルは一般的アクセス規則だけでType0 5件、Type7 8件に分類できた。
- ただし再生成された`fill_sig`はFLOPを50%過小、`fb`はMOPを163%過大に数えたため、
  固有の正解値をinstructionへ追加せず、静的ソース監査に合格していた既存モデルを採用した。
  残る11件は新instructionによる生成モデルを採用した。
- `54049`は予測完了後、partial LLMログのtoken/time集計でFAILED。
  欠損呼び出しを明示記録する一般的な後処理修正後、`54050`と最終`54051`はSUCCESS。

### 最終MAPE（保存済みtarget 117点）

| scope | Runtime before | Runtime after | Power before | Power after | Energy before | Energy after |
|---|---:|---:|---:|---:|---:|---:|
| 全31モデル | 23.289% | 14.779% | 3.657% | 4.253% | 23.443% | 14.638% |
| LULESH 13 | 42.676% | 23.995% | 6.732% | 8.687% | 43.043% | 23.445% |
| LULESH Type0 5 | 14.183% | 10.801% | 7.434% | 8.306% | 13.921% | 8.757% |
| LULESH Type7 8 | 60.484% | 32.242% | 6.293% | 8.926% | 61.245% | 32.625% |

主要runtime MAPEは`stencil_3d`が72.806%から2.861%、LULESH
`acc_final_force`が83.986%から39.843%、`collect_final_force`が82.709%から46.060%、
`hgc`が81.646%から20.207%、`integrateStress`が79.541%から30.567%へ改善した。
Type2はGH1と同じ4係数で再学習したが、`gemm` 21.301%、`trmm` 41.755%は不変だった。

静的監査は31モデル中exact 1、rounding-only 24、mismatch 6、FLOP MAPE 0.396%、
MOP MAPE 1.290%。最終成果物956ファイルのSHA-256と117点のAPE/MAPEを
ローカルで独立再計算して一致した。GH1側のファイルは読み取りのみで変更していない。

LLM生成ログ集計は33試行、172 call、prompt 574,042 tokens、output 121,787 tokens、
合計695,829 tokens、LLM時間1,106.703秒、生成コマンド時間3,973.834秒。

## 2026-11-20 最小フィードバックループ

- 実施日時: 2026-11-20 19:41:05 JST (+0900)
- GitHub リポジトリ: `ohara803/amd-genaspen`
- Git commit: `963c89d42cdc984e125d589bf25979e07454c75e`
- Sirius ジョブID: `50707.pbs`
- キュー: `debug`
- アカウント: `CSPP`
- リソース: `select=1`
- walltime 上限: `00:10:00`
- ROCm module: `rocm/7.2.0`
- 実行条件: `N=67108864`、`iterations=1000`

### 実装

- `axpy.hip.cpp` を追加し、HIPで倍精度AXPYを実装
- 反復ごとの同期を避け、連続してカーネルを投入してHIPイベントで総時間を測定
- AMD SMIの `amdsmi_get_power_info()` を使い、カーネル実行中の電力を `power.csv` に記録
- 先頭要素と末尾要素を期待値と比較し、計算結果を検証
- 計算検証または電力サンプル取得に失敗した場合は非0終了する設計
- 既存の `axpy.cu` は変更なし

### 投入と状態確認

投入コマンド:

```bash
ssh sirius-agent \
  'qsub -N axpy-agent-test -A CSPP -q debug -l select=1 -l walltime=00:10:00 -j oe' \
  < job/payload-sirius.sh
```

- `qsub`: 成功。ジョブID `50707.pbs` を取得
- 投入後の `qstat`: 終了コード0、出力なし（確認時点でキューから退出済み）
- `ls 50707.pbs`: 成功
- 成果物 `summary/commit.txt`: 41 bytes
- 成果物 `summary/power.csv`: 269 bytes
- `tail 50707.pbs -n 100`: 成功したが、計算stdoutではなく `sandbox` 補助スクリプトを表示

### 成否判定

- HIPコンパイル: 成功
- AXPY実行: 成功
- 結果検証: 成功
- AMD SMI電力測定: 成功
- 新規ジョブ投入数: 1
- 再投入: なし

ジョブスクリプトは `set -euo pipefail` を使用し、HIPコンパイルまたは実行が失敗すると成果物コピー前に終了する。`summary/power.csv` と `summary/commit.txt` が生成され、`power.csv` が非空であることから、コンパイル、AXPY実行、結果検証、1件以上の電力サンプル取得は正常終了したと判定した。

### 確認できなかった項目

制限付きSSHの `tail` が計算stdoutではなく補助スクリプトを返したため、カーネル時間、実効帯域、GFLOP/s、平均電力の数値は確認できなかった。未確認の性能数値は成功結果として報告しない。

## 2026-11-20 改良版 `axpy.hip`

- 実施日時: 2026-11-20 23:50:39 JST (+0900)
- テスト対象Git commit: `33b9cadf77d5fe574c17cd55055e2889174cead5`
- 変更内容: `axpy.hip.cpp` を改良版 `axpy.hip` に置換し、ジョブスクリプトのコンパイル対象を更新
- ジョブスクリプト: 実行ログを `000-run.log` に保存し、電力CSVに有効なサンプルがなければ失敗するよう検証を追加
- `axpy.cu`: 変更なし

### 投入結果

- `qsub` 呼び出し: 失敗
- SSHエラー: `Permission denied (keyboard-interactive)`
- ジョブID: 発行なし
- 新規ジョブ投入数: 0
- SSH認証失敗後の再試行: なし

### 成否判定

- GitHubへのコード反映: 成功
- SiriusでのHIPコンパイル: 未実施・未確認
- SiriusでのAXPY実行: 未実施・未確認
- 電力・温度測定: 未実施・未確認

SSH認証が復旧するまで、改良版のコンパイルおよび実行結果を成功とは判定しない。

## 2026-11-21 改良版 `axpy.hip` 再実行

- 実施日時: 2026-11-21 00:00:08 JST (+0900)
- GitHub `main`: `a581eecc7a9b68e9875dc22d59f0b2c47ea6aff6`
- 改良版コードcommit: `33b9cadf77d5fe574c17cd55055e2889174cead5`
- SiriusジョブID: `50716.pbs`
- walltime上限: `00:10:00`
- 実行条件: `N=67108864`、`iterations=1000`

### 状態と成果物

- `qsub`: 成功
- 最初の `qstat`: 状態 `R`
- 20秒後の最終 `qstat`: 出力なし（キューから退出済み）
- `summary/commit.txt`: 41 bytes
- `summary/power.csv`: 231 bytes
- `tail 50716.pbs -n 100`: 計算stdoutではなく `sandbox` 補助スクリプトを表示

### 成否判定

- HIPコンパイル: 成功
- AXPY実行: 成功
- AMD SMI電力測定: 成功
- 新規ジョブ投入数: 1
- 追加投入: なし

ジョブスクリプトは `set -euo pipefail` を使用し、コンパイル、実行、1件以上の電力行、有効な電力値のいずれかの検証に失敗すると成果物コピー前に終了する。`summary/power.csv` と `summary/commit.txt` が生成されたため、これらの処理は正常終了したと判定した。

### 確認できなかった項目

制限付きSSHでは成果物の内容を直接表示できなかったため、カーネル時間、GFLOP/s、平均電力、温度の具体値は未確認。温度取得はプログラム上 `nan` を許容するため、温度測定の成功は判定していない。

## 2026-11-21 ジョブ番号付きログ版の投入試行

- 実施日時: 2026-11-21 00:27:55 JST (+0900)
- GitHub `main`: `fa46fd3db6e2ba875a0365aedc30e3f07261c075`
- 予定ログ名: `summary/run_<ジョブ番号>.log`
- `qsub` 呼び出し: 失敗
- SSHエラー: `mux_client_request_session: read from master failed: Broken pipe`、続いて `Permission denied (keyboard-interactive)`
- ジョブID: 発行なし
- 新規ジョブ投入数: 0
- SSH認証失敗後の再試行: なし

ジョブが作成されなかったため、コンパイル、実行、実行時間、GFLOP/s、電力、温度はいずれも未実施・未確認。

## 2026-11-21 `axpy.hip` 実行結果の再取得

- 実施日時: 2026-11-21 00:53:11 JST (+0900)
- GitHub `main` / ジョブ実行commit: `eb9ef02661735d93d3e132ecb2fea96f88a8d437`
- SiriusジョブID: `50726.pbs`
- walltime上限: `00:10:00`
- ROCm / HIP: `7.2.0` / `7.2.26015-fc0010cf6a`
- 実行条件: `N=67108864`、`iterations=1000`

### 状態と成果物

- `qsub`: 成功
- 最初の `qstat`: 状態 `R`
- 約30秒後の最終 `qstat`: 出力なし（キューから退出済み）
- `ls 50726.pbs`: `summary/run_50726.log`、`summary/power.csv`、`summary/commit.txt` を確認
- `tail 50726.pbs -n 100`: `sandbox` 補助スクリプトを表示
- `scp` により上記3成果物の内容を回収
- 実行ログ末尾: `AGENT_TEST_SUCCESS`

### 実行結果

- HIPコンパイル: 成功
- AXPY実行: 成功
- 問題サイズ: `67108864`
- 反復回数: `1000`
- 総カーネル時間: `0.441831 s`
- 平均カーネル時間: `0.441831 ms`
- 性能: `303.776151 GFLOP/s`（`0.303776 TFLOP/s`）
- 測定対象: HIP GPU 0 / PCI `0002:02:00.0`
- 温度ソース: GPU metrics hotspot
- 電力・温度サンプル数: 9
- 平均電力: `583.889 W`（最小 `137 W`、最大 `749 W`）
- 平均温度: `53.000 C`（全サンプル `53 C`）
- 追加投入: なし

### 成否判定

実行ログに `=== Completed ===` と `AGENT_TEST_SUCCESS` があり、ジョブ内でコンパイル、AXPY実行、1件以上のCSV行、有効な電力値の検証をすべて通過した。回収した `power.csv` には9件の有効な電力値と温度値があり、`commit.txt` は投入対象のcommitと一致した。したがって、`axpy.hip` のHIPコンパイル、MI300A上の実行、性能結果の出力、AMD SMIによる電力・温度測定、および結果回収は成功と判定した。

## 2026-11-21 GitHub経由でSiriusの固定ディレクトリへ配置

### 目的

ローカルで作成した以下のディレクトリをGitHub経由でSiriusの固定ディレクトリへ配置する。

- `hip_kernels`: 単独実行可能なHIPプログラム16本
- `hip_kernels_only`: カーネル関数のみのHIPファイル16本
- 配置先: `/work/CSPP/ohara_803/20261120_amd_genaspen`

### 接続方法の使い分け

`sirius-agent` は通常のログインシェルではなく、PBS操作用の制限付き接続である。確認時点では `qsub`、`qstat`、ジョブ成果物用の `ls` と `tail` は使用できるが、通常の `git` やファイル操作コマンドは拒否された。

PBSジョブ内ではGitHubから `$PBSWRAP_WORK` へcloneできる。ただし、固定ディレクトリ `/work/CSPP/ohara_803/20261120_amd_genaspen` はジョブ内に読み取り専用で公開されるため、`$PBSWRAP_WORK` から固定ディレクトリへ `cp` や `mv` を行うことはできない。

用途ごとの接続方法は次のとおり。

- コンパイル・GPU実行: `sirius-agent` でPBSジョブを投入し、ジョブ内で `$PBSWRAP_WORK` へGitHubをcloneする。
- 固定ディレクトリへの配置: 通常SSH接続を使用し、ログインシェルからGitHubをcloneする。

### 通常SSH接続の確立

MacBook側で次のコマンドを実行し、Verification codeを入力する。

```bash
ssh -M -S /tmp/codex-sirius-login.sock -fN \
  ohara_803@sirius.ccs.tsukuba.ac.jp
```

オプションの意味:

- `-M`: 後続のSSH接続で共有できるマスター接続にする。
- `-S`: 共有接続のソケットパスを指定する。
- `-f`: 認証後に接続をバックグラウンドへ移す。
- `-N`: リモートコマンドを実行せず、接続だけを維持する。

このコマンド自体はファイルを配置しない。認証済み接続を作成し、後続の `ssh -S /tmp/codex-sirius-login.sock ...` で再利用するためのものである。

### 配置手順

1. ローカルで対象ディレクトリだけをcommitし、`origin/main` へpushする。
2. `git ls-remote origin refs/heads/main` でGitHub側のSHAを確認する。
3. 通常SSH接続で配置先の既存内容と同名ディレクトリの有無を確認する。
4. 配置先直下の一時ディレクトリへGitHubをcloneする。
5. cloneしたHEADが期待するSHAと一致し、両ディレクトリにHIPファイルが16本ずつあることを確認する。
6. 同名ディレクトリが存在しないことを確認してから、2ディレクトリだけを配置先へ移動する。
7. 一時cloneディレクトリを削除し、配置先のファイル一覧と件数を再確認する。

今回使用したGitHubコミット:

```text
501eec2b109e95ca36c3626462d1cb0eaf7ea271
```

通常SSH経由の処理例。`EXPECTED_SHA` は配置するコミットに置き換える。

```bash
ssh -S /tmp/codex-sirius-login.sock \
  ohara_803@sirius.ccs.tsukuba.ac.jp '
    set -euo pipefail
    target=/work/CSPP/ohara_803/20261120_amd_genaspen
    staging="$target/.github-sync"
    EXPECTED_SHA=501eec2b109e95ca36c3626462d1cb0eaf7ea271

    test ! -e "$staging"
    test ! -e "$target/hip_kernels"
    test ! -e "$target/hip_kernels_only"

    git clone --quiet --depth 1 --branch main \
      https://github.com/ohara803/amd-genaspen.git "$staging"

    test "$(git -C "$staging" rev-parse HEAD)" = "$EXPECTED_SHA"
    test "$(find "$staging/hip_kernels" -maxdepth 1 -type f -name "*.hip" | wc -l)" -eq 16
    test "$(find "$staging/hip_kernels_only" -maxdepth 1 -type f -name "*.hip" | wc -l)" -eq 16

    mv "$staging/hip_kernels" "$target/"
    mv "$staging/hip_kernels_only" "$target/"
    rm -rf -- "$staging"
  '
```

同名ディレクトリがすでに存在する場合、この例は `test ! -e` で停止する。既存データを暗黙に上書きまたは削除せず、内容を確認してから更新方法を決める。

### 今回の結果

- GitHub `origin/main` へのpush: 成功
- 通常SSH接続: 成功
- 配置元コミットのSHA確認: 成功
- `hip_kernels`: 16ファイル配置済み
- `hip_kernels_only`: 16ファイル配置済み
- 既存の `runs` ディレクトリ: 変更なし
- 一時cloneディレクトリ: 削除済み

### 失敗した試行

ジョブ `50772.pbs` では、PBSジョブから固定ディレクトリへ書き込もうとした。`pbswrap` により固定ディレクトリが読み取り専用で公開されるため、この方式では配置できなかった。この失敗から、固定ディレクトリの更新には通常SSH接続が必要であることを確認した。

## 2026-11-25 MI300A Type0 axpy/copy/dot係数学習・予測評価

### 目的と入力

- 対象: Type0の `axpy`、`copy`、`dot`
- GPU: AMD Instinct MI300A
- ROCm: 7.2.0（HIP 7.2.26015）
- 実行時検出wavefront size: 64 lanes
- 測定元: `measurement/run_all.sh.o50858`
- 学習: 3カーネル×7サイズ = 21点
- target: 3カーネル×3サイズ = 9点
- train/target重複: 0
- 成功ジョブがcloneしたGitHub commit: `a4d8dd0da939ccb7aa54409549bb90c54b84d4f7`

学習にはtrain行だけを使い、target行は係数またはRidge alphaの選択に使用していない。runtimeは既存Type0式`total_bytes / bw`へ相対誤差重み付き原点回帰で有効帯域をfitした。powerは実測runtimeをrate分母とする`warp/s`、`FLOP/s`、`load-byte/s`、`store-byte/s`の4特徴量を標準化し、`1/power_W^2`重み付きRidgeを使用した。alphaはtrain内のleave-one-size-out MAPEで選んだ。

### ジョブ履歴

1. `51384.pbs`: 失敗。PBSWRAPがジョブ内の`/work`を隔離するため、兄弟ディレクトリのGenASPEN、Ollama、測定入力が見えなかった。MI300A/ROCmとwavefront=64の検出後、入力snapshot段階で停止した。成果物と失敗ログはSiriusの`runs/51384.pbs`に保存済み。
2. `51385.pbs`: 成功。プロジェクト配下へ新規`pbswrap_stage_type0_20261125`を作り、GenASPEN、venv site-packages、Ollama、モデルblobをハードリンクで読み取り専用公開した。別mountのPython 112 MBと`uv` 38 MBだけ通常コピーした。ジョブ内ではさらに`$PBSWRAP_WORK`へ作業コピーを作成した。

成功ジョブ後の追加投入は行っていない。ログインノードではコンパイルまたはGPU計算を行っていない。Sirius上のcanonical GenASPENと`amd_mi300a.aspen`は変更していない。

### 学習結果

- 有効帯域: `3399.4782046459172 GB/s`
- runtime train MAPE: `15.220027709479616%`
- runtime leave-one-size-out MAPE: `17.499441099102576%`
- power Ridge alpha: `1e-12`
- power train MAPE: `6.769286284567999%`
- power leave-one-size-out MAPE: `9.049918369465694%`
- power設計行列: 4列、rank 2。axpyとdotが同一静的比率を持つため強い共線性があり、係数の個別解釈はしない。

暫定machine modelへ追加した係数:

```text
param bw = 3399.4782046459172 * giga
param power_warp_size = 64
param power_intercept_0 = -65.957357973521539
param power_warp_0 = 5.124770434364279e-08
param power_flop_0 = 2.6223009997370891e-10
param power_load_0 = 1.9450565509013352e-10
param power_store_0 = 1.0009317363736603e-10
```

### 公式cached-model target評価

保存した9件の`uv run --no-sync kernels/run_kernel_size_energy.py --aspen --reuse -f -l -s -r -p ...`標準出力から算出した。

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 9 | 15.272385% | 11.977122% | 8.335272% |
| axpy | 3 | 11.128804% | 10.787769% | 6.369210% |
| copy | 3 | 23.402993% | 14.563279% | 12.310033% |
| dot | 3 | 11.285358% | 10.580319% | 6.326573% |

- 予測コマンド: 9/9 return code 0
- runtime/power/energy欠損・NaN・Inf・0以下: 0
- Python raw係数とC++ predictorの一致検査: 9/9成功
- 予測前後のstaged application model SHA-256: 3/3不変
- 保存済みmanifest: 65件、ローカル再検証エラー0

### GenASPEN生成のtoken・時間

| kernel | prompt tokens | completion tokens | LLM stage time |
|---|---:|---:|---:|
| axpy | 12,903 | 920 | 83.006521 s |
| copy | 12,892 | 1,026 | 63.108368 s |
| dot | 12,896 | 887 | 38.297640 s |
| total | 38,691 | 2,833 | 184.412528 s |

各カーネルについてJSON IR生成とASPEN生成の2区間を個別保存している。コマンド全体時間、解析各phase時間、生response、thinking、metadataも成果物に含む。

### 生成モデルと`--reuse`の監査

現在のGenASPEN workflowは新規modelを`generation_debug/.../application_model.aspen`へ保存したが、今回の`uv --reuse`が読む作業コピーの`kernels/<kernel>/app.aspen`へ自動反映しなかった。したがって上の公式値は既存cached application modelによる結果である。

- axpy生成モデル: source/static truthと一致
- copy生成モデル: source/static truthと一致
- dot生成モデル: `flops [1]`。source/static truthは`flops [2]`で不一致

成功後は追加ジョブ禁止のため再投入していない。新規生成3モデルの特徴量を係数式へ直接入れた診断値は、9点全体でpower MAPE `13.614919%`、energy MAPE `9.637579%`。これは保存済み`uv`標準出力から算出した公式値ではなく、dotのfeature error影響を示す診断値として分離した。

### 成果物

- Sirius: `runs/51385.pbs/summary/type0_axpy_copy_dot_51385.tar.gz`
- ローカルarchive: `results/type0_axpy_copy_dot_51385.tar.gz`
- ローカル展開先: `results/type0_axpy_copy_dot_51385/`
- 実行ログ: `results/type0_axpy_copy_dot_51385/EXECUTION_LOG.md`
- 公式9点: `results/type0_axpy_copy_dot_51385/evaluation/official_end_to_end_comparison.csv`
- MAPE: `results/type0_axpy_copy_dot_51385/evaluation/mape_summary.csv`
- 係数: `results/type0_axpy_copy_dot_51385/training/type0_model.json`
- machine model before/provisional/diff: `results/type0_axpy_copy_dot_51385/machine_models/`
- token/time: `results/type0_axpy_copy_dot_51385/generation/`
- 全予測stdout/stderr・commands: `results/type0_axpy_copy_dot_51385/predictions/`

## 2026-11-26 MI300A Type0 runtime高密度グリッド再測定

### 目的と実験点

- 対象: Type0の `axpy`、`copy`、`dot`
- GPU / ROCm: AMD Instinct MI300A / 7.2.0
- SiriusジョブID: `51388.pbs`
- キュー / walltime上限: `mcrp` / `00:30:00`
- ジョブがcloneしたGitHub commit: `6d4d66a36365177d263ff3e8d78e0eab85c91fe2`
- 新規ジョブ投入数: 1
- 再投入: なし

学習サイズは`16,777,216`から`2,147,483,648`まで2倍刻みの8点とした。
検証サイズは隣接する学習点の間の幾何中点を整数へ丸めた次の7点とし、
学習点との重複を避けた。

```text
23,726,566
47,453,133
94,906,266
189,812,531
379,625,062
759,250,125
1,518,500,250
```

3カーネルについて学習24点、検証21点、合計45点を新しく実測した。
最大サイズで2本のhost配列と2本のdevice配列が使用する領域は合計64 GiBで、
従来の4.1B点よりメモリ圧迫を抑えた。HIPソースとイベント計測順序は変更していない。

### 実行結果

- 保存ステータス: `SUCCESS`
- HIPコンパイル: 3/3成功
- 実測: 45/45点成功
- 公式GenASPEN cached-model予測: 21/21点成功
- 学習済み単一帯域: `3784.2604938964796 GB/s`
- 学習runtime MAPE: `5.45400601242516%`
- LLM prompt/completion tokens: `0 / 0`（前回のcached application modelを再利用）
- canonical GenASPENと標準MI300A machine modelの変更: なし

| group | validation points | runtime MAPE |
|---|---:|---:|
| all | 21 | 4.605848% |
| axpy | 7 | 3.740782% |
| copy | 7 | 6.407758% |
| dot | 7 | 3.669005% |

検証点をサイズ別に3カーネル平均すると、MAPEは次のとおりだった。

| n | runtime MAPE |
|---:|---:|
| 23,726,566 | 9.5822% |
| 47,453,133 | 4.8853% |
| 94,906,266 | 3.3934% |
| 189,812,531 | 2.5851% |
| 379,625,062 | 3.6996% |
| 759,250,125 | 4.1321% |
| 1,518,500,250 | 3.9633% |

`axpy`と`dot`の実効帯域は16.8M付近では約3.1--3.2 TB/sで、問題サイズと
ともに増加し、2.147Bでは約3.87 TB/sへ達した。`copy`も2.147Bで約4.14 TB/sを
維持した。したがって今回の上限2.147Bまで4.1B点のような帯域低下は観測されず、
上限として妥当だった。一方、最小側23.7Mでは`axpy`/`dot`の誤差が約12.5%あり、
16.8Mを含む範囲全体を単一帯域だけで表すと立ち上がり領域の誤差が残る。
また、定常域では`copy`の実効帯域が`axpy`/`dot`より高いため、単一帯域の妥協値では
`copy`の大サイズ側に約7.7--9.1%のruntime過大予測が残った。

### 時間と成果物監査

- HIPコンパイル: 5 s
- 45点測定: 417 s
- cached GenASPEN作業コピー作成: 2 s
- 21点公式予測: 3.429735 s
- 係数学習: 0.004509 s
- MAPE評価: 0.003105 s

CSV行数は測定45、予測21、比較21で期待値と一致した。保存manifestを再検証した
ところ、`timings/job_stages.jsonl`以外はすべて一致した。同ファイルだけは解析側が
manifestを作成した後、payload側が最終stage時間を1行追記したため不一致となった。
性能値・測定値の破損ではない。成功後の追加投入を避けるため再実行はせず、将来の
実行ではmanifest後の追記が起きないようpayloadを修正した。

### 保存先

- Sirius: `runs/51388.pbs/summary/type0_runtime_grid_51388.tar.gz`
- ローカルarchive: `results/type0_runtime_grid_51388.tar.gz`
- ローカル展開先: `results/type0_runtime_grid_51388/`
- 実行ログ: `results/type0_runtime_grid_51388/EXECUTION_LOG.md`
- 45点測定: `results/type0_runtime_grid_51388/input_snapshot/measurement_summary.csv`
- 21点比較: `results/type0_runtime_grid_51388/evaluation/runtime_comparison.csv`
- MAPE: `results/type0_runtime_grid_51388/evaluation/mape_summary.csv`
- runtime係数: `results/type0_runtime_grid_51388/training/runtime_model.json`
- 区間別token/time: `results/type0_runtime_grid_51388/timings/`

## 2026-11-26 MI300A Type0 power・energy事後評価

成功済み`51388.pbs`の実測45点と公式runtime/static-feature予測21点を再利用した。
新しいSiriusジョブは投入せず、canonical GenASPENおよび標準MI300A machine modelは
変更していない。power係数は学習24点だけから、前回と同じ4特徴量
`warp/s`、`FLOP/s`、`load-byte/s`、`store-byte/s`を標準化した重み付きRidgeで
学習した。Ridge alphaはtrain内leave-one-size-out MAPEにより選択した。

### 学習結果

- Ridge alpha: `1e-5`
- power train MAPE: `2.706007171961945%`
- power leave-one-size-out MAPE: `4.71951737950407%`
- 実測power CVの最大値: `1.96%`
- wavefront size: 64
- 学習行 / 検証行: 24 / 21
- 解析時間: `0.174224 s`
- LLM prompt/completion tokens: `0 / 0`

暫定machine model用power係数:

```text
param power_warp_size = 64
param power_intercept_0 = 191.97399270641279
param power_warp_0 = 2.7511003018011889e-08
param power_flop_0 = 4.1563097551290708e-11
param power_load_0 = 1.6303114531409915e-10
param power_store_0 = 5.3732427769554478e-11
```

3カーネルでは特徴量間に強い共線性があり、標準化後の設計行列rankは2である。
したがって各係数を独立した物理量として解釈せず、4項を合わせた予測モデルとして扱う。

### 検証結果

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 21 | 4.605848% | 2.909455% | 2.433751% |
| axpy | 7 | 3.740782% | 1.226551% | 3.206171% |
| copy | 7 | 6.407758% | 5.686418% | 1.583769% |
| dot | 7 | 3.669005% | 1.815396% | 2.511312% |

実測runtimeと正確な静的特徴量を電力モデルへ与えた場合のpower MAPEは`1.840875%`、
公式の予測runtime/static featuresを与えたend-to-end power MAPEは`2.909455%`だった。
差分は主にruntime予測誤差がrate特徴量へ伝播した分である。

copyではruntimeを平均的に過大予測する一方でpowerを過小予測するため、積であるenergyの
誤差が相殺され、power MAPE `5.686418%`に対してenergy MAPEが`1.583769%`となった。
したがってenergy MAPEの低さだけをruntime/power各モデルの精度と解釈しない。

### 保存先

- 解析実行ログ: `results/type0_runtime_grid_51388/power_energy/EXECUTION_LOG.md`
- 21点比較: `results/type0_runtime_grid_51388/power_energy/evaluation/power_energy_comparison.csv`
- MAPE: `results/type0_runtime_grid_51388/power_energy/evaluation/mape_summary.csv`
- power誤差分解: `results/type0_runtime_grid_51388/power_energy/evaluation/power_error_decomposition.csv`
- power係数: `results/type0_runtime_grid_51388/power_energy/training/power_model.json`
- 暫定machine model: `results/type0_runtime_grid_51388/power_energy/machine_model/`

## 2026-11-26 MI300A Type0 6カーネル再学習・予測評価

### 実験構成

- SiriusジョブID: `51389.pbs`
- キュー / walltime上限: `mcrp` / `00:30:00`
- ジョブがcloneしたGitHub commit: `b4f139729edd1323f7ad3d910ad803aa7d6ce9d1`
- GPU / ROCm: AMD Instinct MI300A / 7.2.0
- 既存実測: `51388.pbs`のaxpy/copy/dot 45点
- 新規実測: softmax/gelu/relu 45点
- 合計: 6カーネル、学習48点、保持した検証42点
- 新規ジョブ投入数: 1
- 再投入: なし

新規3カーネルも、学習には16,777,216から2,147,483,648まで2倍刻みの8点、
検証には隣接学習点の幾何中点7点を使用した。静的特徴量はcached ASPEN modelの
定義に統一し、softmax=`3 FLOP/16B load/8B store`、
gelu=`9 FLOP/8B load/8B store`、relu=`0 FLOP/8B load/8B store`とした。

### 学習結果

- runtime単一帯域: `4028.8748926229428 GB/s`
- runtime train MAPE: `17.69695194293325%`
- power Ridge alpha: `0.0001`
- power train MAPE: `3.563628435658902%`
- power leave-one-size-out MAPE: `4.0850476598223375%`
- power設計行列: 4列、rank 3

暫定power係数:

```text
param power_warp_size = 64
param power_intercept_0 = 696.84688697035699
param power_warp_0 = 4.2273139764141306e-09
param power_flop_0 = 1.8916771292358184e-11
param power_load_0 = 3.9786731475372178e-12
param power_store_0 = 8.2564726101838488e-12
```

rank deficientであるため、power係数は個別の物理量として解釈せず、組み合わせた
予測器として扱う。

### 42点の公式end-to-end評価

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 42 | 17.194398% | 2.737702% | 16.771001% |
| axpy | 7 | 8.303741% | 2.709129% | 10.343465% |
| copy | 7 | 3.040873% | 2.478775% | 1.873813% |
| dot | 7 | 8.209812% | 3.285538% | 9.645877% |
| softmax | 7 | 32.910710% | 2.374336% | 29.754953% |
| gelu | 7 | 47.717409% | 2.960639% | 46.169533% |
| relu | 7 | 2.983843% | 2.617794% | 2.838367% |

native C++ runtime/power/energy predictorとPython直接式の一致検査は42/42点成功した。
power MAPEは全体2.74%だが、energyはruntime誤差の影響を受けて16.77%となった。

### runtime誤差の考察

- reluの実効帯域は大サイズ側で約4.12 TB/sとなりcopyとほぼ一致する。単一bwの
  Type0モデルでruntime MAPE約2.98%に収まった。
- softmaxのASPEN modelは`a[i]`と全thread共通の`a[0]`をともに毎要素loadとして
  16B計上する。しかし`a[0]`はcacheで再利用されるため、論理byte数から計算した
  実効帯域は約5.46 TB/sとなる。このtraffic過大計上によりruntimeを約33%過大予測した。
- geluは`tanh`を含む計算コストが支配的で、16B/要素から換算した実効帯域は
  約2.12 TB/sに留まる。単一memory bw式はruntimeを約48%過小予測した。
- このため、同じ1次元elementwise/Type0分類でも、softmaxにはcache reuseを反映した
  trafficモデル、geluにはtranscendental/SFUまたはcompute項が必要である。

6カーネルを一つの単一bwへまとめると、元のaxpy/dotも新しい高めのbwに引かれて
runtime MAPEが約8.3%へ悪化した。copy/reluは約3%であるため、次の改善では
Type0を少なくともpure-memory群とspecial-function群へ分けるか、runtime式へ
memory時間とcompute/SFU時間を併設する必要がある。

### 実行・監査

- 新規3カーネルHIPコンパイル: 5 s
- 新規45点実測: 407 s
- cached model staging: 3 s
- 42点公式予測: 6.921993 s
- LLM prompt/completion tokens: `0 / 0`
- 実測power CV最大値: `1.96%`
- CSV行数: 測定90、予測42、比較42
- 保存manifest: 全件一致
- canonical GenASPEN / MI300A machine modelの変更: なし

### 保存先

- Sirius: `runs/51389.pbs/summary/type0_six_kernel_grid_51389.tar.gz`
- ローカルarchive: `results/type0_six_kernel_grid_51389.tar.gz`
- ローカル展開先: `results/type0_six_kernel_grid_51389/`
- 実行ログ: `results/type0_six_kernel_grid_51389/EXECUTION_LOG.md`
- 90点測定: `results/type0_six_kernel_grid_51389/input_snapshot/measurement_summary.csv`
- 42点比較: `results/type0_six_kernel_grid_51389/evaluation/end_to_end_comparison.csv`
- MAPE: `results/type0_six_kernel_grid_51389/evaluation/mape_summary.csv`
- runtime/power係数: `results/type0_six_kernel_grid_51389/training/`
- machine model: `results/type0_six_kernel_grid_51389/machine_model/`
- token/time: `results/type0_six_kernel_grid_51389/timings/`

## 2026-11-26 softmax source照合と修正

`51389.pbs`で測定したsoftmaxを指定された参照カーネルと照合したところ、完全実行版は
`max_val`更新を省略して`exp`を使用し、kernel-only版も`a[i]`の読み方と`exp`が参照と
異なっていた。次の2ファイルを同じ参照カーネルへ統一した。

- `hip_kernels/softmax.hip`
- `hip_kernels_only/softmax_kernel.hip`

修正後は`max_val = a[0]`、`ai = a[i]`、条件付きmax更新、`expf`、`sum /= sum`、
`b[i] = sum`の順序で一致する。cached ASPEN modelの論理特徴量は3 operations、
16B load、8B storeであり、総数は変更していない。

このソース修正は成功済みジョブ`51389.pbs`の後に行ったため、同ジョブのsoftmax実測は
修正前コードの結果である。修正後softmaxの実測値として再利用せず、次回のGPU測定で
再取得してから6カーネル係数を再学習する必要がある。成功後の追加ジョブは投入していない。

問題サイズと実効bwの全表、runtime calibrationの式と学習分離、安定性の統計は
`TYPE0_SIX_KERNEL_SIZE_BW_AUDIT.md`へ保存した。

## 2026-11-26 修正softmax再測定・6カーネル再学習

- SiriusジョブID: `51391.pbs`
- ジョブがcloneしたcommit: `710f2af6597de12f591c9b22b65928e2d6cca5c8`
- 保存ステータス: `SUCCESS`
- 新規測定: 修正softmax 15点
- 再利用: axpy/copy/dot=`51388.pbs`、gelu/relu=`51389.pbs`
- 学習 / 検証: 48 / 42点
- 旧softmax行: 0
- カーネル別測定行: 各15、合計90
- native/direct predictor一致: 42/42
- manifest: 全件一致
- 追加投入: なし

修正softmaxはHIPコンパイルに成功し、完全実行版とkernel-only版のsnapshotを成果物へ
保存した。15点測定は168秒、42点公式予測は6.768秒、LLM tokenは0だった。

### 再学習係数

- runtime bw: `4094.8908945950843 GB/s`
- runtime train MAPE: `18.833254374710318%`
- power Ridge alpha: `3.1622776601683795e-05`
- power train MAPE: `3.801110422909954%`
- power leave-one-size-out MAPE: `4.4020650955020075%`

### 42点end-to-end MAPE

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 42 | 18.317903% | 3.576270% | 18.224545% |
| axpy | 7 | 9.781969% | 3.119713% | 12.315784% |
| copy | 7 | 3.039304% | 2.556400% | 3.564380% |
| dot | 7 | 9.689553% | 3.692677% | 11.633539% |
| softmax | 7 | 35.822624% | 2.642726% | 32.233529% |
| gelu | 7 | 48.560304% | 6.750842% | 45.087723% |
| relu | 7 | 3.013663% | 2.695262% | 4.512318% |

修正softmaxは修正前より平均3.83%高速になり、論理実効bwは全15点で
`5184.718--5696.480 GB/s`となった。67M以上のCVは`0.930%`、134M以上は
`0.419%`で安定する。ただし共通`a[0]`loadを毎要素計上した論理値であり、物理HBM
帯域ではない。softmaxの高速化により6カーネル単一bwがさらに上昇し、axpy/dotと
geluのruntime誤差も悪化した。これは単一bw統合の不適合をさらに裏付ける。

### 保存先

- Sirius: `runs/51391.pbs/summary/type0_softmax_corrected_51391.tar.gz`
- ローカルarchive: `results/type0_softmax_corrected_51391.tar.gz`
- ローカル展開先: `results/type0_softmax_corrected_51391/`
- MAPE: `results/type0_softmax_corrected_51391/evaluation/mape_summary.csv`
- 42点比較: `results/type0_softmax_corrected_51391/evaluation/end_to_end_comparison.csv`
- 係数: `results/type0_softmax_corrected_51391/training/`
- 修正softmax 15点: `results/type0_softmax_corrected_51391/measurement/corrected_softmax.log`
- source snapshot: `results/type0_softmax_corrected_51391/input_snapshot/softmax*.hip`
- 実行ログ: `results/type0_softmax_corrected_51391/EXECUTION_LOG.md`

## 2026-12-09 softmax/gelu application model再生成・静的特徴量検証

### 実験構成

- 成功ジョブID: `53488.pbs`
- キュー / walltime上限: `mcrp` / `00:30:00`
- ジョブがcloneしたcommit: `1f03bc274308820d369f2a24985368e2107b4201`
- モデル生成入力サイズ: `n=4,000,000,000`
- 生成回数: softmax/gelu各1回
- 公式ASPEN予測サイズ: `270,000,000`、`1,000,000,000`、`4,000,000,000`
- 予測metric: flop、load bytes、store bytes
- GPUカーネル実測: なし

先行ジョブ`53487.pbs`は、PBSWRAP stageに`kernels/softmax`と`kernels/gelu`が
存在しないことを事前検査で検出し、モデル生成前に終了した。最小のkernel directoryを
ジョブ内に作成するよう修正し、`53488.pbs`で生成と予測に成功した。成功後の追加投入はない。

### 再生成モデルの一致

| kernel | byte完全一致 | nと整形を除くsemantic token一致 |
|---|---:|---:|
| softmax | false | true |
| gelu | false | true |

byte完全一致しない理由は、既存キャッシュがsoftmax=`n=1,000,000,000`、
gelu=`n=6,000,000,000`の固定値かつ4-space indentである一方、再生成モデルは
`n=$SIZE`かつ3-space indentであるためである。演算、load/store、data、execute構造は
両カーネルとも同一だった。

### ソース静的解析との誤差

| kernel | metric | source期待値/要素 | 3点MAPE | 符号付き平均誤差 |
|---|---|---:|---:|---:|
| softmax | flop | 3 | 0.0% | 0.0% |
| softmax | load | 16 B | 0.0% | 0.0% |
| softmax | store | 8 B | 0.0% | 0.0% |
| gelu | flop | 8 | 12.5% | +12.5% |
| gelu | load | 8 B | 0.0% | 0.0% |
| gelu | store | 8 B | 0.0% | 0.0% |

softmaxは`a[0]`と`a[i]`の2 load、`b[i]`の1 store、subtract/`expf`/divideの
3 operationsとして完全一致した。geluはベンチマーク実行コードの
`flops_per_iteration=8*n`（`tanh`を除外）に対し、再生成モデルは`tanh`を1 operation
として`9*n`を出力するため12.5%過大となる。`tanh`を1 operationとして数える規約なら
gelu flopも3サイズすべて誤差0%である。

上表はASPENと既存ベンチマークが採用するlogical element規約である。softmaxの
`a[0]`は`if (i < n)`の外にあるため、256-thread blockのlaunch切り上げも静的に数える
厳密な規約では、270,000,000点だけ128 extra threadsによる1,024 Bの追加loadがある。
その規約での同点のload APEは`0.000023704%`、3点load MAPEは`0.000007901%`で、
1,000,000,000点と4,000,000,000点は256で割り切れるため0%である。

### 3サイズの予測値

| kernel | n | flop | load bytes | store bytes |
|---|---:|---:|---:|---:|
| softmax | 270,000,000 | 810,000,000 | 4,320,000,000 | 2,160,000,000 |
| softmax | 1,000,000,000 | 3,000,000,000 | 16,000,000,000 | 8,000,000,000 |
| softmax | 4,000,000,000 | 12,000,000,000 | 64,000,000,000 | 32,000,000,000 |
| gelu | 270,000,000 | 2,430,000,000 | 2,160,000,000 | 2,160,000,000 |
| gelu | 1,000,000,000 | 9,000,000,000 | 8,000,000,000 | 8,000,000,000 |
| gelu | 4,000,000,000 | 36,000,000,000 | 32,000,000,000 | 32,000,000,000 |

### 生成時間・トークン

| kernel | prompt tokens | completion tokens | LLM stage時間 | command wall time |
|---|---:|---:|---:|---:|
| softmax | 12,939 | 1,468 | 95.482 s | 213.562 s |
| gelu | 12,947 | 1,293 | 41.628 s | 77.753 s |
| 合計 | 25,886 | 2,761 | 137.110 s | 291.315 s |

### 保存先

- Sirius: `runs/53488.pbs/summary/type0_regenerated_models_53488.tar.gz`
- ローカルarchive: `results/type0_regenerated_models_53488.tar.gz`
- ローカル展開先: `results/type0_regenerated_models_53488/`
- 実行ログ: `results/type0_regenerated_models_53488/EXECUTION_LOG.md`
- モデル比較: `results/type0_regenerated_models_53488/model_comparison.csv`
- 全18 metric比較: `results/type0_regenerated_models_53488/static_predictions/static_feature_errors.csv`
- MAPE: `results/type0_regenerated_models_53488/static_predictions/static_feature_summary.csv`
- stage別token/time: `results/type0_regenerated_models_53488/generation_metrics/`
- 保存manifest: 45件すべて一致

## 2026-12-09 MI300A Type0均衡型machine model calibration

### 分類確認

- SiriusジョブID: `53491.pbs`
- ジョブがcloneしたcommit: `bbd00ddfece277c206c826a9153727724d9c3f5a`
- 学習: 6カーネル x 8サイズ = 48点
- 保持検証: 6カーネル x 7サイズ = 42点
- GPU再測定 / LLM生成: なし / なし

`gpu_runtime_prediction.cpp`では、sparse専用分岐に入らないregular modelは
`access_type==0`の`(load+store)*element_size/bandwidth`を使う。
`gpu_power_prediction.cpp`はmatrix、sparse、stencilのいずれにも該当しないmodelを
`get_access_type()==0`として`power_*_0`係数へ送る。native routing auditにより、
axpy/copy/dot/softmax/gelu/reluの6カーネルすべてでruntime=`Base/access_type_0`、
power=`Access type : 0`を確認した。

### calibration方針と係数

平均MAPEだけではなく、kernel別学習MAPEの最大値を第一目的として最小化する
lexicographic minimax LPを使用した。同点解では全点平均APEを最小化し、powerはさらに
非負制約と最小rate係数を用いてrank deficientな相殺解を抑制した。

- runtime bw: `3833.328781108055 GB/s`
- runtime最大学習kernel MAPE: `45.120752%`
- power最大学習kernel MAPE: `4.490157%`
- `power_intercept_0 = 755.02542123655849`
- `power_warp_0 = 0`
- `power_flop_0 = 8.6257073019740848e-13`
- `power_load_0 = 0`
- `power_store_0 = 8.6952038742673366e-13`

較正コードは`type0/calibrate_type0_balanced.py`、Sirius payloadは
`job/payload-type0-balanced-calibration-sirius.sh`へ保存した。canonical GenASPENと
canonical MI300A machine modelは変更せず、ジョブ内コピーと成果物だけに反映した。

### 42点native end-to-end MAPE

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 42 | 18.072953% | 0.823939% | 17.754185% |
| axpy | 7 | 3.930458% | 0.809119% | 3.379799% |
| copy | 7 | 5.411368% | 1.753665% | 5.725772% |
| dot | 7 | 3.867214% | 1.417035% | 2.686308% |
| softmax | 7 | 45.090203% | 0.064251% | 44.997289% |
| gelu | 7 | 45.050394% | 0.012561% | 45.049425% |
| relu | 7 | 5.088083% | 0.887004% | 4.686516% |

従来較正の全体MAPE `18.317903% / 3.576270% / 18.224545%`から、
`18.072953% / 0.823939% / 17.754185%`へ改善した。kernel別最大MAPEはruntimeが
`48.560304% -> 45.090203%`、powerが`6.750842% -> 1.753665%`、energyが
`45.087723% -> 45.049425%`となった。

単一bwの妥協点ではsoftmaxとgeluのruntime誤差が約45%で均衡する。softmaxの論理traffic
過大計上とgeluの`tanh`計算時間を同じ`bytes/bw`だけで表すため、片方を改善するともう
片方が悪化する。したがって45%は今回のminimax探索不足ではなくType0 runtime式の構造限界
であり、さらに改善するにはcache reuse/SFU compute項またはsubtype分離が必要である。

### 実行・保存

- runtime calibration: `0.230 s`
- power calibration: `0.161 s`
- 42点native予測: `6.896 s`
- LLM prompt/completion tokens: `0 / 0`
- native/direct一致: 42/42
- routing audit: 6/6 Type0
- manifest: 120件すべて一致
- Sirius: `runs/53491.pbs/summary/type0_balanced_calibration_53491.tar.gz`
- ローカル: `results/type0_balanced_calibration_53491/`
- 実行ログ: `results/type0_balanced_calibration_53491/EXECUTION_LOG.md`
- machine model: `results/type0_balanced_calibration_53491/machine_model/`
- baseline比較: `results/type0_balanced_calibration_53491/evaluation/baseline_vs_balanced.csv`

## 2026-12-09 MI300A Type1--5 10カーネル較正

### 実行とデータ分離

- 成功ジョブID: `53500.pbs`
- ジョブがcloneしたcommit: `c98b4c3b9deb48e13f860bd50352fdfe78fea9b4`
- 学習: 33点、保持検証: 33点（kernel・problem sizeの重複なし）
- GPU: AMD MI300A、ROCm 7.2.0、power polling 50 ms
- 全新規測定点のplateau品質: `CHECK_ACTIVE_ONLY`
- LLM prompt/completion tokens: `0 / 0`

`53498.pbs`はPBSWRAP名前空間外のGenASPEN pathを参照して初期検査で終了し、
コンパイル・GPU実行は行っていない。`53499.pbs`は38点の実測を完了したが、
手計算側がstencil_2dのboundary store項を余分に加えたためnative/direct監査で停止した。
実測は有効なため保存し、`53500.pbs`では検証点を学習に流用せず、別サイズ24点を
Type1/2/4の補助学習データとして追加した。

過大サイズによるMI300Aの急減速を避け、Type1は5,120--14,336、Type2は
640--2,560、Type4は4,096--16,384を学習範囲とした。stencil_3dは2冪leading
dimensionのpartition/stride効果を避けるため、学習300/400/500/600/700、検証
350/450/550/650を使用した。ただし非2冪でも周期的な帯域変動が残った。

### 33点native end-to-end MAPE

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 33 | 6.576370% | 2.765788% | 6.982821% |
| gemv | 3 | 10.726640% | 1.831506% | 8.936585% |
| syr | 3 | 7.351668% | 1.504460% | 6.504343% |
| trmv | 3 | 11.355857% | 4.253768% | 13.847689% |
| gemm | 3 | 2.269979% | 5.651251% | 3.638803% |
| symm | 3 | 2.521664% | 3.391297% | 3.214062% |
| trmm | 3 | 1.249594% | 5.171186% | 3.921397% |
| stencil_1d | 5 | 2.737975% | 0.252855% | 2.983976% |
| stencil_2d | 3 | 5.742366% | 1.498475% | 5.930109% |
| stencil_3d | 4 | 15.518355% | 2.962025% | 13.252813% |
| laplace | 3 | 5.867872% | 2.750936% | 8.174331% |

Type1--5のnative routingを全10カーネルで確認し、static flop/load/storeと
runtime/power/energyのnative/direct一致も全33点で確認した。Type3 runtimeには
job-local `stencil_1d_multiplier`を追加したが、canonical GenASPEN sourceとcanonical
MI300A machine modelは変更していない。

### 時間・保存先

- runtime係数学習: `11.610 s`
- power係数学習: `0.029 s`
- 33点native予測: `4.323 s`
- Sirius archive SHA256: `3fe586efa57032d57476969f77eff7f44b5861e44d454f0ad48f46bd074f6b78`
- ローカルarchive: `results/type1_5_calibration_53500.tar.gz`
- ローカル展開先: `results/type1_5_calibration_53500/`
- 最終表: `results/type1_5_calibration_53500/evaluation/mape_summary.csv`
- 全点比較: `results/type1_5_calibration_53500/evaluation/end_to_end_comparison.csv`
- machine model: `results/type1_5_calibration_53500/machine_model/`
- 実行ログ: `results/type1_5_calibration_53500/EXECUTION_LOG.md`

## 2026-12-09 MI300A SpMV/SpMM/LULESH Type6/Type7較正

### 実行構成と再試行

- 成功ジョブID: `53512.pbs`
- ジョブがcloneしたcommit: `da1306dc88f539e769aa98a269cfa2eb7501bd20`
- GPU: AMD MI300A、ROCm 7.2.0、power polling 50 ms
- 測定: 15カーネル x 7サイズ = 105点
- 学習 / 保持検証: 60 / 45点
- 全105点のplateau品質: `CHECK_ACTIVE_ONLY`
- power CV最大値: `2.25%`（SpMV、n=16,000,000）
- LLM prompt/completion tokens: `0 / 0`

SpMV/SpMMは学習サイズ1M/4M/8M/16M、保持検証サイズ2M/6M/12Mを使用した。
LULESH 13カーネルは学習メッシュ96/128/160/192、保持検証112/144/176を
使用した。問題サイズとphaseは全カーネルで固定し、保持検証点は係数学習へ使用していない。

失敗ジョブの原因と扱いは次の通り。

- `53504.pbs`: HIP replay launch macroの式/文の扱いを修正。GPU測定前に終了。
- `53505.pbs`: full/replay/kernel-only compileとsmokeは成功したが、native power CSVが
  未生成だったため測定開始時に終了。AMD SMI samplerを追加した。
- `53506.pbs`: 105点の実測を完了後、存在しない
  `kernels/run_lulesh_size_energy.py` のコピーで終了。実測は完全なため保存した。
- `53510.pbs`: 全compile/smoke後、PBSWRAP出力名前空間の53506測定を直接参照できず終了。
- `53511.pbs`: 測定再利用と予測器build後、古いPBSWRAP stageにSpMV/SpMM/LULESHの
  app modelがないことを検出して終了。
- `53512.pbs`: 53506の105点をPBSWRAP入力領域へstageして件数を検査し、app modelも
  `/work/CSPP/ohara_803/genaspen` から入力snapshotへstageして完走した。

AGENTS.mdの「最初のジョブが成功したら追加投入しない」に従い、53512成功後の追加PBS投入は
行っていない。

### HIPコードと実行確認

- full application: `hip_kernels/spmv.hip`、`hip_kernels/spmm.hip`、
  `hip_kernels/lulesh*.hip`
- kernel-only: `hip_kernels_only/spmv_kernel.hip`、
  `hip_kernels_only/spmm_kernel.hip`、`hip_kernels_only/lulesh/*.hip`
- full SpMV/SpMM/LULESH、LULESH 13 replay、kernel-only 18 translation unitsを
  MI300A上でHIP compileした。
- full 3本とLULESH 13 replayのsmokeは
  `FULL_AND_KERNEL_ONLY_HIP_SMOKE_SUCCESS`。kernel-onlyは18 object生成を確認した。
- `calcMonotonicQForElems` と `applyMaterialPropertiesForElems` はkernel-only compile対象には
  含めたが、参照workflowに従い性能測定・学習・保持検証から除外した。

### runtime/power model

- SpMV/SpMM runtime/power: Type6 Ridge
- LULESH irregular 8カーネル runtime: Type7 Ridge
- LULESH regular 5カーネル runtime: Type0 + shared
  `lulesh_regular_multiplier=1.074931036669176`
- LULESH 13カーネル power: Type7 Ridge
- Ridgeのalphaはproblem-size leave-one-outで、kernel別最大MAPE + 0.25 x 平均MAPEを
  最小化して選択した。

Type6 runtimeのalphaは`1e-11`、Type7 runtimeは`3.1622776601683795`、
Type6 powerは`0`である。canonical GenASPEN sourceとcanonical MI300A machine modelは
変更せず、予測器patchと係数はジョブ内コピーおよび成果物machine modelだけへ反映した。

### 45点native end-to-end MAPE

| group | points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 45 | 20.813521% | 4.808174% | 19.168710% |
| spmv_spmm | 6 | 1.338966% | 1.452221% | 2.739150% |
| lulesh_all | 39 | 23.809606% | 5.324474% | 21.696334% |
| spmv | 3 | 1.930689% | 2.668642% | 4.614437% |
| spmm | 3 | 0.747244% | 0.235801% | 0.863864% |
| fill_sig | 3 | 9.955019% | 2.769345% | 10.351495% |
| integrateStress | 3 | 17.922537% | 4.877039% | 12.299239% |
| acc_final_force | 3 | 82.270091% | 10.850115% | 80.343319% |
| hgc | 3 | 34.863341% | 4.938146% | 31.664482% |
| fb | 3 | 14.848517% | 3.916694% | 11.686324% |
| collect_final_force | 3 | 83.359948% | 10.575216% | 81.590294% |
| accelerationForNode | 3 | 12.748481% | 5.749041% | 8.334208% |
| applyAccelerationBoundaryConditionsForNodes | 3 | 9.223961% | 1.868807% | 7.947039% |
| calcVelocityForNodes | 3 | 7.531493% | 6.164580% | 8.144918% |
| calcPositionForNodes | 3 | 8.646096% | 6.766644% | 8.270899% |
| calcKinematicsForElems | 3 | 7.122077% | 0.289861% | 7.379810% |
| calcStrainRates | 3 | 7.256496% | 7.109454% | 4.071582% |
| calcMonotonicQGradientsForElems | 3 | 13.776822% | 3.343225% | 9.968738% |

SpMV/SpMMはruntime/powerとも低誤差である。一方、共有Type7 runtime式は
`acc_final_force`と`collect_final_force`を約82--83%過小予測し、`hgc`も約35%過小予測した。
前二者はnode-to-element corner listを用いる可変長・間接gather/reductionであり、静的な
flop/load/store/warpと派生比だけでは、不規則access、coalescing、cache miss、依存的な
loop長とstallを区別できない。学習点でも前二者のMAPEが81.68%/82.94%、leave-one-size-out
でも78.51%/79.97%だったため、保持検証だけの異常ではなく共有Type7式の構造不足である。
powerも前二者は実測565--588 Wに対して予測628--648 Wとなり、memory stallによる低い
active powerを静的カウンタだけで表せず約10--11%の誤差が残った。

次の改善候補は、同じ測定を用いてType7にkernel別の単一scaleを追加するか、
gather/reduction subtypeを分離することである。今回は追加ジョブ禁止制約のため、この45点表を
実際にnative predictorで検証済みの最終値として保存した。

### 時間・保存先

- 測定時刻: 2026-12-09 07:14--07:26 JST
- 係数学習: runtime `0.137 s`、power `0.033 s`
- 45点native予測: `0.323 s`
- manifest: 316件すべてSHA-256一致
- archive SHA-256:
  `0268998dbf6f45db1f89d155b51620ffdad48d8cb830d666157d8a192085055f`
- Sirius: `runs/53512.pbs/work/summary/type6_7_calibration_53512.tar.gz`
- ローカルarchive: `results/type6_7_calibration_53512.tar.gz`
- ローカル展開先: `results/type6_7_calibration_53512/`
- 最終表: `results/type6_7_calibration_53512/evaluation/mape_summary.csv`
- 全点比較: `results/type6_7_calibration_53512/evaluation/end_to_end_comparison.csv`
- measurement summary: `results/type6_7_calibration_53512/input_snapshot/measurement_summary.csv`
- calibrated machine: `results/type6_7_calibration_53512/machine_model/`
- route audit: `results/type6_7_calibration_53512/native_predictions/routing_audit.csv`
- 実行ログ: `results/type6_7_calibration_53512/EXECUTION_LOG.md`

## 2026-12-09 GH1 CUDA / Julia / JLIR+LLMのMI300A比較（初回失敗）

- GitHub commit: `6de3dd408e6411326071cfb6227f616a0dc85979`
- Siriusジョブ: `53600.pbs`（mcrp、walltime 30分）
- 結果: `FAILED`
- HIP FMO N=24は6カーネルすべて測定成功。
- Julia FMO N=24の最初の`gmat_clr`でGPU memory access faultとなった。
- 原因: CUDAの`blocks`をAMDGPU.jlの`@roc gridsize`へ移す際に、誤って
  `threads * blocks`を渡していた。AMDGPU.jlの`gridsize`はワークグループ数なので、
  128倍のグループが起動してprivate-G配列外へアクセスした。
- 併せて、FMOのAspen `param n`は分子サイズNではなくP/Q/N^2/P^2の派生trip countで
  あるため、GH1サイズ別モデルをNで上書きしないよう評価処理を修正した。
- GH1上のファイルは読み取り専用で確認し、変更していない。

### 再投入 `53610.pbs`

- GitHub commit: `acdfafb1f56b5fb60a1b3520b3f658419d7aca72`
- Julia FMO N=24はlaunch geometry修正後、6カーネルすべて実行成功。
- `ifc_clear`の電力区間が0.236秒となり、50 ms周期のサンプルが5点だけだったため、
  最低8点を要求するmerge検査で停止した。
- 単発runtime中央値から計算した反復数は同期・launch overheadを含み、非同期batchでは
  同じ反復数が短時間で終わることが原因である。単発runtime値は維持し、電力区間だけ
  monotonic実時間が指定秒数に達するまでbatchを追加する修正を行った。

### 再投入 `53615.pbs`

- 実行commit: `910448c41a3de8074ad645289d97f1cf28f1b63a`
- FMO 84行、XSCG 78行、合計162行のHIP/Julia runtime・power・energy測定は完了。
- 最小power sample数は9、全162点のキーは重複なし。
- port/compile 59秒、FMO測定547秒、XSCG測定474秒。
- モデル生成直前、CUDA/HIP生成器専用のinstrumentationを構造の異なるJulia生成器へ
  適用して停止した。測定データは完全なので、SHA-256付きCSVを次ジョブの入力として
  再利用し、追加GPU測定を行わない。

### 再投入 `53641.pbs`（SUCCESSマーカー誤判定）

- 実行commit: `979ec44112fa1bf6386b68032f70334389a5fb60`
- 測定162行の再利用監査は成功。
- 6生成コマンドはすべてreturn code 1。raw modelは2/6だけ保存され、どちらもAspen
  parserで`call`構文エラーとなった。
- HIP 2件はconfig loaderが存在しないXSBench sourceも先に読んだため開始前に失敗。
- Julia directはFMO関数名が現行extractorの`*_kernel!`規則に一致せず失敗。
- JLIR XSBenchはconverter未対応の`shl`演算で失敗。
- JLIR directとJulia XSBenchはモデル本文を生成したが、未定義`call helper()`構文を出力し、
  非対話PBSでexpert入力を求めてEOFとなった。
- `run_logged_command.py`の子return codeとモデルparser成否を最終statusへ反映していなかったため、
  calibration例外後にも`SUCCESS`を書いた。研究上の成功とは扱わない。
- 次ジョブでは6件すべてを明示監査し、AMD生成失敗は失敗結果として保存する。一方、GH1の
  FMO保存済み特徴量表とXSBench/CG Aspenモデルから性能MAPE評価を独立に完遂する。

## 2026-12-09 Sirius HIP app model再生成・Aspen解析検証

Sirius上のGenASPEN/Ollama（`device=amd_mi300a`、`gpt-oss:120b`）で、通常10、
SpMV/SpMM 2、LULESH 15の計27 HIP kernelからapp modelを再生成した。

- 生成ジョブ: `53597.pbs`（mcrp、walltime 30分）
- 生成コマンド成功: 27 / 27
- `application_model.aspen`生成: 27 / 27
- prompt/completion tokens: 26,139 / 4,811
- LLM stage合計時間: 303.590 s
- 生成ジョブの集計は、通常10 kernelの参照modelが古いstageになかったことと、
  LULESH debug directory名のprefix差により2 / 27の`PARTIAL`になった。生成自体の
  失敗ではないため、生成済みmodelを別の計算ノードジョブで再検証した。

検証ジョブ`53628.pbs`は比較用archiveのdirectory階層が1段ずれ、17 / 27のみ判定した。
階層を修正した最終検証ジョブ`53630.pbs`（mcrp、walltime 10分）では、27 / 27の生成modelを
Sirius上のAspen `flop_prediction`、`load_prediction`、`store_prediction`でparse・評価できた。
validator commitは`48d7fbb583ea0b0854f133a1f09b4368323f7dbb`、結果は`COMPLETE`である。

### 既存CUDA由来app modelとの静的特徴量比較

| group | kernels | result |
|---|---:|---|
| gemv/syr/trmv/gemm/symm/trmm/stencil_1d/2d/3d/laplace | 10 | flop/load/storeすべて一致 |
| SpMV | 1 | flop/load/storeすべて一致 |
| SpMM | 1 | flop/store一致、load APE 59.960938% |
| LULESH | 15 | Aspen parse成功。ただし多くのflop/load/store APEが約99.99% |

LULESH差分の主因はparameter semanticsである。例として`acc_final_force`の既存modelは
`n`をmesh一辺としてtrip countを`(n+1)^3`や`8*n^3`で表すが、HIPからの再生成modelは
`n=$SIZE`をlogical thread数としてtrip countを`n`や`8*n`で表した。検証値`n=192`を
両modelへ同じように渡すと、生成modelは4,608 flop、既存modelは169,869,000 flopとなる。
したがって、Sirius上でのHIPからAspen構文への変換とAspen tool実行は成功したが、LULESHを
既存prediction workflowへ採用するには、`n`をmesh一辺へ統一するか、生成modelの`n`へ
logical thread数を渡す明示的な変換が必要である。SpMMのload差も採用前にload-count規則を
確認する。今回の検証ではcanonical GenASPEN source、machine model、採用中app modelを
置換していない。

### 保存先

- 生成結果: `results/hip_model_regeneration_53597/`
- 最終検証結果: `results/hip_model_validation_53630/`
- 全kernel比較: `results/hip_model_validation_53630/model_validation.csv`
- 最終summary: `results/hip_model_validation_53630/summary.json`
- 最終archive SHA-256:
  `e65706aec1daa6bc3589d288a690654dcab67319f709036311b55c824acc1b6a`

## 2026-12-09 SpMM/LULESH application context・instruction修正

前回の`53597.pbs`は設定名が`hip_campaign.json`であり、GenASPENのapplication context
自動読込条件`inputs_<application>.json`を満たしていなかった。生成ログにも
`Loaded application context`はなく、LULESHではapplication contextを使用していなかった。

既存instruction本体は変更せず、次の短いaddendumを新規作成してHIP->JSON IRと
JSON IR->Aspenの両instruction末尾へ追加した。

- `n`の意味・派生サイズ・型・global array extentはapplication contextを優先する。
- LULESHは`n`をmesh edge lengthとし、`numElem=n^3`、`numNode=(n+1)^3`、
  `numNodeBC=(n+1)^2`、corner traversalを`8*n^3`とする。
- SpMMは`n=nnz`、`NUM_VECS=1024`。row/colは各nonzeroで1回、j loop内は
  `n*1024`回とし、atomicAddを1 load + 1 store、乗算+加算の2 flopとする。
- 32-bit integerと64-bit Real_t/doubleを区別し、空`execute` blockを出力しない。

application contextは別JSONとし、既存modelの予測値はプロンプトへ与えていない。
設定名を`inputs_spmm_lulesh_*.json`、contextを同名の
`examples/application_context/spmm_lulesh_*.json`としたことで、全生成ログに
`Loaded application context`が記録された。

初回`53647.pbs`は15 / 16 modelをAspen parseできたが、`integrateStress`が空の
`execute` blockを生成したため`PARTIAL`となり、予測前に停止した。addendumへ
SpMMの2 flopと空block禁止だけを追記し、`53658.pbs`でSpMMとintegrateStressの2件だけ
再生成した。残り14件は53647成果物を再利用した。

### 最終結果 `53658.pbs`

- Job status: `SUCCESS`
- application context読込: 再生成2 / 2（前段53647では16 / 16）
- app model生成・Aspen flop/load/store parse: 16 / 16
- SpMM: 2 flop/iteration、row/colは4-byte、atomic resultはload+storeとして生成
- LULESH: mesh edge `n`から`n^3`、`(n+1)^3`、`8*n^3`を使うmodelへ修正
- 2件の再生成prompt/completion tokens: 42,918 / 10,832
- 2件のLLM stage合計: 138.588 s
- 係数学習: runtime 0.162 s、power 0.034 s
- 45点native予測: 0.563 s

| model set | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|
| 旧cached model・全45点 | 20.813521% | 4.808174% | 19.168710% |
| corrected model・全45点 | 23.041289% | 5.464736% | 20.667827% |
| corrected SpMV/SpMM・6点 | 1.338966% | 1.452221% | 2.739150% |
| corrected LULESH・39点 | 26.380108% | 6.082046% | 23.426085% |

SpMMは静的load数が旧modelと39.980469%異なるが、Type6係数を同じtraining dataで
再学習すると保持3点のMAPEはruntime 0.747244%、power 0.235801%、energy 0.863864%で
旧結果と同じになった。LULESHでは`fill_sig`、`integrateStress`、`accelerationForNode`、
`calcKinematicsForElems`のruntime MAPEは改善した一方、`calcVelocityForNodes`、
`calcPositionForNodes`、`calcStrainRates`などが悪化し、LULESH全体では2.57 point悪化した。
サイズ意味の修正と予測式の精度は別問題であり、現行の共有Type7/regular multiplierでは
修正後の静的特徴量を十分に吸収できていない。canonical app/machine modelは置換していない。

### 保存先

- instruction addendum: `type6_7/spmm_lulesh_instruction_addendum.md`
- application context: `type6_7/spmm_lulesh_application_context.json`
- 最終結果: `results/spmm_lulesh_repaired_53658/`
- 静的比較: `results/spmm_lulesh_repaired_53658/model_validation.csv`
- MAPE表: `results/spmm_lulesh_repaired_53658/calibrated/evaluation/mape_summary.csv`
- 全45点: `results/spmm_lulesh_repaired_53658/calibrated/evaluation/end_to_end_comparison.csv`
- archive SHA-256:
  `2b76ec0af9f8af0419784cb460170414d8c47ada445e9c6cfbe66420ba999d68`

## 2026-12-09 Julia-only / JLIR+LLM 31カーネル MI300A最終評価

- 非公開fallback stage: `53679.pbs` (`SUCCESS`、SHA-256照合済み)
- 最終評価: `53680.pbs`はJulia `hgc!`構文エラー、`53681.pbs`はJLIR hgc欠落で失敗。
- 修正後最終ジョブ: `53682.pbs` (`SUCCESS`)
- 実行commit: `166ed4839020fd7cd3416544082495461687b8a5`
- 測定: 31カーネル、254行（header除く）。予測検証: 2手法各117点。
- 選択モデル: Julia-only / JLIR+LLMとも31件。各手法25件はSirius上の
  `gpt-oss:120b`生成、6件は生成不能だったLULESH成分のGH1 fallback。
- GH1本体は変更せず、fallbackモデル本体はPublic GitHubへ置かず、Siriusの
  ジョブ成果物経由でのみ使用した。`model_provenance.csv`に全31件の来歴を保存。

### 予測MAPE

| method | 範囲 | points | runtime | power | energy |
|---|---|---:|---:|---:|---:|
| Julia-only | 全点 | 117 | 37.737539% | 55,185,059.609485% | 37.457226% |
| JLIR+LLM | 全点 | 117 | 43.385102% | 55,185,059.111542% | 45.459379% |
| Julia-only | stencil_3d除外 | 113 | 35.533558% | 8.710633% | 35.260439% |
| JLIR+LLM | stencil_3d除外 | 113 | 41.381035% | 8.195064% | 43.545855% |

全点power MAPEは`stencil_3d`の予測電力約`1.215e10 W`という外れ値に支配される。
実測は約752--753 Wで、4点のpower APEは約`1.613e9%`。中央値power APEは
Julia-only 1.226584%、JLIR+LLM 1.632940%であり、全体平均は典型誤差を表さない。
LULESH 39点だけではruntime/power/energy MAPEがJulia-only
68.374452%/17.951886%/67.913653%、JLIR+LLM
84.687468%/16.221728%/91.719684%だった。

### FLOP/MOP静的監査とGH1比較

| system / model set | method | models | FLOP MAPE | MOP MAPE |
|---|---|---:|---:|---:|
| Sirius AMD生成のみ | Julia-only | 25 | 24.443937% | 28.771913% |
| Sirius AMD生成のみ | JLIR+LLM | 25 | 0.044351% | 3.610404% |
| Sirius + GH1 fallback | Julia-only | 31 | 19.851327% | 23.203166% |
| Sirius + GH1 fallback | JLIR+LLM | 31 | 0.039835% | 2.911626% |
| GH1 Gemma参照 | Julia-only | 30 valid | 11.782615% | 3.519481% |
| GH1 Gemma参照 | JLIR+LLM | 31 | 0.039752% | 1.290323% |

AMD Julia-onlyではLULESH 6成分がFLOP/MOPともほぼ100%過小で、`n`をmesh edgeの
まま`execute [n]`にして`n^3`へ展開できていないことが主因。JLIR+LLMのFLOPはGH1と
ほぼ同等だが、MOPはboundary条件33.333%、SpMV/SpMM各20%などによりGH1より悪い。
したがってAMD machine model係数だけでなく、app model静的特徴量生成の修正が優先。

### 係数・ログ・成果物

- MI300A machine modelを全測定のtrain点で再学習して保存。
- Type0 calibrated bandwidth: 3987.135078 GB/s。
- 生成コマンド記録: 88件、累積11526.084秒。
- JLIR benchmarkログから回収できたtoken下限値: input 205,300、output 61,032、
  total 266,332、172 LLM calls、49 stage records、累積4688.947秒。
  初期axpyとJulia-direct側などtoken表示のないログは含まない。
- 結果: `results/julia_phase2_final_53682/`
- archive: `results/julia_phase2_final_53682.tar.gz`
- archive SHA-256:
  `400ce37952ec8c79441e301d89eec6a7a8ddd4c9ee62bd1b270de3069e2b3210`
- ジョブ内checksumは全成果物で一致し、自己参照した`SHA256SUMS.txt`自身だけ不一致。
  後続用payloadではmanifest自身を対象外に修正した。

## 2026-12-09 GH1 CUDA / Julia / JLIR+LLMモデルのMI300A比較（最終監査）

- Siriusジョブ: `53651.pbs`（実行commit `7ad8e1140685397b025181eecd4894f93c2953ec`）
- 結果: `SUCCESS`（比較評価と最終監査の完走。AMD側6経路すべての生成成功を意味しない）
- 実行時間: 457秒。既存ジョブ`53615`の測定162行をSHA-256監査して再利用し、追加GPU測定は行っていない。
- 評価行: performance 100行、static 400行。全153成果物のSHA-256を再検証し不一致0件。
- GH1上の参照ファイルは読み取り専用で取得し、変更していない。

### AMD上の代表モデル生成監査

| method | FMO direct | XSBench lookup |
|---|---|---|
| HIP（CUDA lineage） | コマンド成功、FLOP/load/store/runtime予測成功。ただしarchive collectorが実保存先を回収できずstatus上は`model_copied=0` | Ollama接続失敗 |
| Julia direct | raw model保存、`call`構文でAspen parser失敗、非対話expert入力でEOF | 同左 |
| JLIR+LLM | raw model保存、`call`構文でAspen parser失敗、非対話expert入力でEOF | JLIR converterが`shl`未対応 |

厳格なarchive内判定ではraw model 3/6、parser-valid model 0/6だった。一方、HIP FMO directは
生成ログ上でAspen toolの4指標予測まで成功しているため、「生成成功・成果物回収失敗」と区別する。
そのモデルを生成時サイズN=58（logical work items 1,464,616）で静的解析すると、
FLOP APE 99.345947%、MOP APE 92.417062%であり、構文は実行可能でも静的精度は低い。

### GH1由来モデルをMI300A実測へ適用した性能MAPE

| method | family | points | runtime | power | energy |
|---|---|---:|---:|---:|---:|
| CUDA direct（HIP実測） | FMO | 14 | 903.760% | 8.361% | 922.037% |
| CUDA direct（HIP実測） | XSCG | 18 | 24.545% | 11.450% | 23.855% |
| Julia direct | FMO | 14 | 39.636% | 612,592,000.983% | 35.104% |
| Julia direct | XSCG | 18 | 34.215% | 3,894,717,809.304% | 36.495% |
| JLIR+LLM | FMO | 18 | 16.701% | 8.847% | 11.540% |
| JLIR+LLM | XSCG | 18 | 17.744% | 7.337% | 20.775% |

CUDA/FMO runtimeは`ifc_clear`の外挿誤差（kernel MAPE 4169.302%）に支配される。Juliaの巨大な
power MAPEは実測電力がゼロだったためではなく、`gmat_clr`と`CG_update_x_r_z`で直接生成モデルの
静的特徴量が外れ、回帰器が64.4～362.8 GW相当を外挿したためである。中央値power APEは
CUDA 7.767%、Julia 6.555%、JLIR+LLM 6.031%であり、平均値のみでは典型誤差を表さない。

### GH1モデル生成の静的MAPE

| method | family | points | FLOP | MOP bytes |
|---|---|---:|---:|---:|
| CUDA direct | FMO | 14 | 14.160835% | 6120.687434% |
| CUDA direct | XSCG | 18 | 0.003041% | 97.119140% |
| Julia direct | FMO | 14 | 28.469372% | 34.066645% |
| Julia direct | XSCG | 18 | 0.021540% | 2.083409% |
| JLIR+LLM | FMO | 18 | 0.017725% | 0.000000% |
| JLIR+LLM | XSCG | 18 | 0.590447% | 0.000087% |

FMO direct kernel単体でも、AMD HIP生成（N=58）はFLOP/MOP APE 99.346%/92.417%、
GH1 CUDA direct（N=67）は99.128%/94.155%、GH1 JLIR+LLM（3点平均）は約0.106%/0%だった。
したがって今回の差はAMD machine modelより前段のapp model静的特徴量生成が主因である。

### 保存先

- archive: `results/cross_impl_mi300a_53651.tar.gz`
- 展開結果: `results/cross_impl_mi300a_53651/`
- 生成監査: `results/cross_impl_mi300a_53651/generation/status.csv`
- 性能MAPE: `results/cross_impl_mi300a_53651/evaluation/performance_mape_by_kernel.csv`
- 静的MAPE: `results/cross_impl_mi300a_53651/evaluation/static_generation_mape.csv`

## 2026-12-09 FMO direct / XSBench application-context・instruction最小修正

- 最終成功ジョブ: `53687.pbs`、実行commit: `19ba06a8272380a026b3441c00a01e959a599a55`
- 実行時間379秒、生成4件すべてでapplication context読込、新instruction使用、command成功、
  model回収、具体サイズ代入後のAspen parse成功を確認した。
- 直前のSirius再生成ではXSBench contextファイルをコピーしたが、config名が`amd_*.json`で
  loaderの`inputs_*.json`条件を満たさず、実際にはcontextを使っていなかった。FMOにはcontextが
  存在しなかった。今回は言語別directoryの`inputs_fmo_direct.json`と`inputs_xsbench.json`から
  HIP/Julia両方でcontextを読み込ませ、FMO direct用contextを新設した。
- 元promptは変更せず、新しいprompt copyへ
  `cross_impl_mi300a/fmo_xsbench_instruction_amd_v2.md`だけを追記した。修正内容はhelperの再帰展開、
  JSON `calls=[]`、Aspen `call`禁止、global memoryのみ計上、XSBench active UNIONIZED pathの
  3 execute blockと2 NuclideGridPoint load、FMO context集計の使用、`param n`必須である。
- HIP生成器の既存Ollama接続先`127.0.0.1:11435`をjob-local copyだけ`11434`へ修正した。
- 失敗監査: `53678`はOllama初回load待ち、`53683`はHIP port不一致とJuliaの`param n`欠落、
  `53686`はHIP templateの`$SIZE`未置換監査とHIP XSBenchのlocal `distribution`誤計上を検出した。

### AMD再生成モデルの静的MAPE

| language | target | FLOP | MOP bytes |
|---|---|---:|---:|
| HIP | FMO direct | 0.002679% | 0.000163% |
| HIP | XSBench | 0.000046% | 0.000122% |
| Julia | FMO direct | 0.002679% | 0.000163% |
| Julia | XSBench | 0.000046% | 0.000122% |

### 再calibration後の予測MAPE

| language | target | runtime | power | energy |
|---|---|---:|---:|---:|
| HIP | FMO direct | 9.843331% | 9.385367% | 8.970864% |
| HIP | XSBench | 25.909480% | 11.907609% | 27.349041% |
| Julia | FMO direct | 10.511173% | 4.538832% | 5.585910% |
| Julia | XSBench | 28.184337% | 7.347679% | 27.143768% |

- prompt/completion tokens: 79,771 / 24,611
- LLM metadata elapsed: 232.426秒、4生成command合計: 330.684秒
- archive: `results/fmo_xsbench_instruction_retry_53687.tar.gz`
- 展開結果: `results/fmo_xsbench_instruction_retry_53687/`
- archive SHA-256: `7a8ea380791ba9c212660b54d3d6961addec2cf4354add932880455b9c5f96db`

## 2026-12-09 GH1モデルの専用4係数・最小FMO補正（実行準備）

- 対象は元のGH1生成モデル比較。直前のAMD instruction v2再生成結果とは分離する。
- Runtimeは既存係数を固定する。PowerはFMOとXSBenchだけを
  `wavefronts/s, FLOPs/s, load bytes/s, store bytes/s` の専用4係数Ridgeへ変更し、
  CGは既存係数を固定する。
- XSBenchは既存訓練点N=67,108,864に、GH1と同じ未測定7訓練サイズを追加する。
  3つの予測対象サイズは学習へ使用しない。
- CUDA direct FMOのMOP補正は1規則だけとする。`ifc_clear`の`n`は既に三角数の
  総trip countなので、再度三角数へ展開せず`execute[n]`として扱う。他カーネルは補正しない。
- 実行payload: `job/payload-cross-impl-dedicated4-sirius.sh`
- calibration/evaluation: `cross_impl_mi300a/dedicated4_compare.py`
- PBS job、commit、結果、所要時間は実行完了後に追記する。

### 初回ジョブ53696.pbs

- 実行commit: `7856069d621d77ee3ee82413c3905ad45d32b684`
- 追加XSBench測定14行は完了し、7サイズ×2実装、最小power sample数22を監査した。
- 評価開始時、staged GenASPENに存在しない`.venv/bin/python`を参照して失敗した。
- 測定値は`results/dedicated4_minimal_53696/measurement/xsbench_extra_train.csv`へ保全した。
- retryではGPU測定を繰り返さず、この14行をSHA-256付きで再利用する。

### 成功retry 53700.pbs

- 実行commit: `8aca34964b1465cbb0e0c64823db18991ac40dd7`
- 状態: `SUCCESS`、全処理9秒。LLM呼出・tokenは0。GPU追加測定は行わず、
  `53696.pbs`の14行を再利用した。
- 監査: measurements 176行、performance 100行、static 200行、
  FMO/XSBench/CG別集計9行、予測失敗0件。
- 専用4係数の訓練MAPE: HIP FMO 2.774582%、Julia FMO 3.054843%、
  HIP XSBench 0.556049%、Julia XSBench 0.207037%。予測対象点は学習に未使用。
- CUDA direct FMOの1規則補正により、MOP MAPEは6120.687434%から13.544577%、
  Runtime MAPEは903.759779%から10.987214%へ低下した。
- FMOの専用4係数はCUDA directでPower 8.342962%→6.424126%、
  Energy 16.435815%→12.779167%へ改善した。JLIR+LLMはEnergyのみ
  11.540360%→9.524260%へ改善し、Powerは8.847052%→11.725883%へ悪化した。
- XSBenchでは既存Runtime誤差がrate分母へ入るため、専用4係数のPower MAPEは
  CUDA/Julia/JLIRで41.765707%/13.319961%/12.917020%となり、既存Powerの
  11.907609%/7.346022%/7.390398%より悪化した。一方、Julia/JLIRのEnergyは
  27.125532%/27.644131%から17.055104%/17.328299%へ改善した。CUDA Energyは悪化した。
- CGは既存係数を固定し、CUDA/Julia/JLIRのRuntime/Power/Energy値は旧評価と同一。
- archive: `results/dedicated4_retry_53700.tar.gz`
- 展開結果: `results/dedicated4_retry_53700/`
- archive SHA-256: `d3318bb5116d20921633d949d11edf06c2135d5aae12eaabfa6d266639684754`
- archive内manifestはjob-local絶対パスをローカル相対パスへ対応付け、
  manifest自身を除く72ファイルでSHA-256不一致0件を確認した。

## 2026-12-09 MI300A Julia/JLIR instruction v2・再キャリブレーション

- 対象: `gelu`, `spmv`, `spmm` と、静的監査で誤差の大きかったLULESH 9成分の
  計12カーネル。予測対象40点は係数学習に使用していない。
- 現行instructionを `julia_amd/instructions/mi300a_v2/` へ複製し、AMDの
  launch domain、4-byte index、atomic RMW、完全ソース集計値だけを追加した。
- モデル生成成功ジョブ: `53691`, `53692`, `53693`, `53701`, `53705`,
  `53706`, `53707`, `53710`。`53710`は改善したJLIR+LLMモデルだけを採用した。
- 初回最終評価`53703`はoverlay重複と負runtimeで失敗。`53708`ではLULESHの
  sparse traitがType6へ先行分岐する問題を検出し、結果を不採用とした。
- runtimeは `intercept_ms + per_thread_ms * cuda_logical_threads` の非負2係数を
  GELU/LULESH成分ごとに4学習点でLP学習した。powerはType7 9特徴Ridgeを維持した。
- 最終ジョブ: `53711.pbs`、状態`SUCCESS`、commit `54b6378`。

| method | runtime baseline→v2 | power baseline→v2 | energy baseline→v2 |
|---|---:|---:|---:|
| Julia direct | 61.057747% → 2.268171% | 12.183903% → 2.329834% | 60.293315% → 3.588213% |
| JLIR+LLM | 77.576870% → 2.268171% | 10.727420% → 2.330000% | 83.699614% → 3.588354% |

| method | FLOP baseline→v2 | MOP baseline→v2 |
|---|---:|---:|
| Julia direct | 51.282451% → 0.000096% | 59.941362% → 0.000059% |
| JLIR+LLM | 0.102763% → 0.010527% | 7.521551% → 0.000059% |

- archive: `results/julia_mi300a_v2_final_53711.tar.gz`
- 展開結果: `results/julia_mi300a_v2_final_53711/`
- 生成記録: 36 command、benchmark input/output token
  `279,224 / 78,397`、LLM call 126、失敗record 0。生成command合計
  5,701.712秒、benchmark metadata合計2,704.210秒、最終calibration/evaluation 61秒。
- archive SHA-256:
  `1bf40fda08ac598dd8c71e084cea94ecbf602c95088b60a80dab8a85cfa21729`

## 2026-12-09 MI300A 一般化instruction再生成・再評価

- 直前の`53711.pbs`は、instruction/application contextに対象別の正解FLOP・load・store、
  配列layout、launch式が入り、さらにカーネル別runtime係数とJLIR側だけのモデル差替えを
  使用していた。このため過度に揃った値は一般変換の評価として採用しない。
- 6個の変換promptを合計3,004行から486行へ縮小し、対象カーネル名、固定`1024`例、
  対象別演算数、対象別layoutを除去した。内容はJSON schema、source control flow、
  FLOP/memory semantics、helper/call、JSON→ASPENの機械的変換だけである。
- application contextは言語意味と型の一般原則だけとし、正解集計値を持たない。
  実launcher由来の外側work-item数だけは実験configの構造入力として与え、内側loop、
  branch、FLOP、memory回数はsource/JLIRから導出した。
- 生成器には対象非依存の処理だけを追加した。source関数引数の問題サイズ記号を`n`へ
  正規化し、Juliaの`!`と余分なMarkdown labelをASPEN表面構文から除去した。後者の変更は
  13モデルで発生したが、実行回数・FLOP・load・storeは変更していない。
- runtime/powerはTypeごとの共有係数だけを学習した。Type7 runtimeとpowerは全成分共通の
  非負minimax-kernel-MAPE LPであり、カーネル別係数は使用していない。予測対象40点は
  係数学習へ使用していない。
- 生成ジョブは`53732`～`53743`。SpMM Julia直接の記号正規化失敗と、LULESH最後の
  JLIR生成時Ollama切断により部分成功アーカイブが生じたため、同じ一般instructionで
  欠損方式だけを再実行した。最終manifestは12カーネル×2方式=24モデルを重複・欠損なしで
  検証した。
- 最終成功ジョブ: `53754.pbs`、状態`SUCCESS`、実行commit
  `dfca8e7e6dd91d4c5391fba0012c32d21a93ae5f`。calibration/evaluationは60秒。

| method | kernels | target points | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|---:|
| Julia direct | 12 | 40 | 51.765931% | 107.075170% | 68.298762% |
| JLIR+LLM | 12 | 40 | 74.738621% | 111.607672% | 151.023454% |

| method | exact models | FLOP MAPE | MOP MAPE |
|---|---:|---:|---:|
| Julia direct | 1/12 | 66.664980% | 76.607438% |
| JLIR+LLM | 0/12 | 0.102763% | 8.400722% |

- 一般化によりJulia直接LULESHのloop/helper multiplicity欠落が顕在化し、多くの静的APEが
  約99.997%になった。JLIR+LLMはFLOPは良いが、SpMV/SpMMおよび一部LULESHのMOPと
  共有電力モデルに大きな誤差が残った。この悪化を正解値注入で補正していない。
- 生成記録: 28 command、benchmark input/output token `85,995 / 41,138`、
  合計127,133 token、LLM call 76、途中失敗record 4。生成command合計3,178.472秒、
  benchmark計測時間1,870.525秒。
- archive: `results/julia_mi300a_general_final_53754.tar.gz`
- 展開結果: `results/julia_mi300a_general_final_53754/`
- archive SHA-256:
  `eef67f26b539f3fdb63ac11c1eb694720dca8b9d79c2dac897ba593343a3e4e6`

## 2026-12-09 XSBench CUDA-direct GH1 Type-6再生成・MI300A評価

- 対象はXSBench CUDA-directだけとし、CGとは別のapplication modelを使用した。
  Runtime分類はGH1の確定XSBenchモデルと生予測結果を参照し、MI300A native
  `Type6 Ridge`へ合わせた。Type-6係数は、別々のSpMV、SpMM、XSBenchモデルの
  学習行をbalanced fitした。PowerはXSBench専用4特徴モデルである。
- Aspen application modelの直接修正は行っていない。既存instructionを複製し、
  helper展開、application-context global role、非アフィンsparse access、record単位を
  対象名・期待集計値なしの一般則として追加し、毎回モデルを再生成した。評価時の変更は
  `param n`のサイズ代入だけである。
- 不採用ジョブ: `53725`（対話expert待ち）、`53731`（helper work欠落）、`53738`
  （application context未読込）、`53741`（sparse gatherをmatrix分類）、`53746`
  （thread-local配列をglobal traffic化）、`53752`（全アクセスをdense化）、`53755`
  （record field数とrecord byte sizeの二重計上）。各ジョブは最終監査で`FAILED`とした。
- 成功ジョブ: `53759.pbs`、commit
  `df3849002df851cdbc8911dd5164936eca33da37`、状態`SUCCESS`、全処理200秒。

| target N | Runtime APE | Power APE | Energy APE |
|---:|---:|---:|---:|
| 33,554,432 | 0.995111% | 0.920302% | 0.083967% |
| 134,217,728 | 0.497483% | 0.202739% | 0.293736% |
| 402,653,184 | 0.402938% | 0.650685% | 0.250369% |
| 3点MAPE | 0.631844% | 0.591242% | 0.209357% |

- Type-6別モデルtarget Runtime MAPE: SpMV 1.930762%、SpMM 0.747311%、
  XSBench 0.631957%。全3 targetでnative標準出力の`Type6 Ridge`を確認した。
- 生成モデル静的精度: FLOP MAPE 4.186246%、MOP byte MAPE 0.000118%（11サイズ）。
- XSBench学習サイズ: 1,048,576、4,194,304、16,777,216、67,108,864、
  268,435,456、536,870,912、1,073,741,824、1,600,000,000。上記3 targetは学習外。
- 生成モデルSHA-256 `0d922b69af0f08589d435cdd543ca3a0f90fd6391297ec718906408e9f5002af`。
  生成直後モデルと評価入力モデルのハッシュ一致、semantic edits 0を確認した。
- LLM accounting: input 34,332 token、output 10,494 token、記録LLM時間
  100.765680秒、生成command時間139.063255秒。
- archive: `results/xsbench_cuda_type6_regenerated_53759.tar.gz`
- 展開結果: `results/xsbench_cuda_type6_regenerated_53759/`
- archive SHA-256:
  `facf9af50fd5870456dbb2d8163a2548fa0ed93d98f5db9e4b573309f00b4e4d`

## 2026-12-10 MI300A Julia-direct 6カーネル・一般instruction再検証

- 対象: `axpy`, `copy`, `dot`, `gemv`, `syr`, `trmv`。Julia直接経路のみを実行し、
  JLIR+LLMの生成・予測は実行していない。
- まず6 promptをSirius stageのGenASPEN標準版へSHA-256一致で復元した
  （commit `eec320e`）。その後、標準版の構成を維持して次だけを一般化した。
  対象名付き例、`NUM_VECS=1024`、対象別正解FLOP/load/store、LULESH helperの
  期待集計値を削除し、ソース由来のGPU軸/逐次loop、scope別実行回数、RMW、型幅、
  Julia列優先layoutの規則を追加した。LULESH JSON promptは標準LULESH版を基礎とした。
- 初回生成`53958/53959`は成功したが、`syr`のnative `A[i,j]`を`stride(n)`としたため
  不採用。全添字が独立GPU座標で逐次/reduction変数がないnative Julia matrix accessは
  direct `stride(0)`とする一般則を1点追加した。対象名や正解集計値は追加していない。
- 最終生成ジョブ: `53979.pbs`, `53980.pbs`、最終評価: `53982.pbs`。すべて
  `SUCCESS`、生成commit `5630ff1599c8cf26a6da437d95fda49810ddde73`。
- machine model係数は成功済み`53682`のMI300A calibrationを固定再利用し、今回の
  予測対象点では再学習していない。

| kernel | points | runtime MAPE | power MAPE | energy MAPE | FLOP MAPE | MOP MAPE |
|---|---:|---:|---:|---:|---:|---:|
| axpy | 4 | 10.036037% | 1.796003% | 9.001252% | 0.000016% | 0.000016% |
| copy | 7 | 1.304588% | 0.109841% | 1.238726% | 0.000000% | 0.000179% |
| dot | 7 | 5.750909% | 0.481497% | 6.206992% | 0.000170% | 0.000015% |
| gemv | 3 | 80.420550% | 8.421682% | 80.505633% | 0.000051% | 0.000132% |
| syr | 3 | 8.260506% | 13.808671% | 7.533440% | 0.000113% | 0.000082% |
| trmv | 3 | 86.209580% | 23.270867% | 83.388831% | 0.000113% | 0.000113% |
| 全27点/6モデル | 27 | 22.748316% | 5.475076% | 22.311435% | 0.000077% | 0.000090% |

- 6生成モデルは`53682`で採用したJuliaモデルと各ファイルのSHA-256が一致した。
  native predictorの表示桁丸めにより静的監査CSV上は`MISMATCH`だが、最大APEは
  0.000179%で、モデル式は6/6 byte-identicalである。
- targetサイズ: axpyは23,726,566/94,906,266/379,625,062/759,250,125、
  copy/dotは23,726,566から1,518,500,250までの7点、gemv/syr/trmvは
  6,144/10,240/12,288。
- LLM accounting: 36 calls、input 92,808 token、output 13,744 token、
  合計106,552 token、LLM記録時間151.802850秒、生成command合計286.828069秒。
- archive: `results/julia_general6_final_53982.tar.gz`
- 展開結果: `results/julia_general6_final_53982/`
- archive SHA-256:
  `5cf3a1098a5622a81d98eedb44f737a8c23f7c839eeff8587eb4c5afb00de9b1`

## 2026-12-10 MI300A Julia-direct 6カーネル・balanced係数calibration

- 対象は`axpy`, `copy`, `dot`, `gemv`, `syr`, `trmv`。job `53982.pbs`の
  Julia ASPENモデルをそのまま再利用し、モデル生成・LLM呼出・GPU再測定は行っていない。
  予測は`run_kernel_size_energy_julia.py --aspen --reuse -f -l -s -r -p`で再実行した。
- calibrationは`phase=train`の29点だけを使用し、`phase=target`の27点はheld outした。
  Runtimeは最大per-kernel MAPEを主目的、Power係数はPower/Energy双方の最大
  per-kernel MAPEを主目的とするlexicographic balanced fitとした。係数はType0/Type1
  共有であり、カーネル固有係数は使用していない。
- 従来calibrationはJulia `syr`の`cuda_logical_threads=n*n`をHIP版と同じ`n`として
  扱っていた。生成済みASPENモデルからlogical-threads式を読み、native predictorと
  同じ`mv_xthread/logical_threads`を使うよう修正した。これによりgemv/trmvとsyrを
  物理的に異なる並列度としてcalibrationできた。
- 成功job: `53990.pbs`、commit
  `0e5aa22d74d8cbdd0a1540f63a9f4caf2725f305`、状態`SUCCESS`。

| kernel | runtime MAPE before→after | power MAPE before→after | energy MAPE before→after |
|---|---:|---:|---:|
| axpy | 10.036037% → 5.573183% | 1.796003% → 1.796003% | 9.001252% → 4.359339% |
| copy | 1.304588% → 5.788690% | 0.109841% → 4.525290% | 1.238726% → 1.473030% |
| dot | 5.750909% → 2.245417% | 0.481497% → 0.466123% | 6.206992% → 2.131327% |
| gemv | 80.420550% → 2.737471% | 8.421682% → 0.699036% | 80.505633% → 3.420183% |
| syr | 8.260506% → 4.124593% | 13.808671% → 7.496426% | 7.533440% → 5.323717% |
| trmv | 86.209580% → 9.537169% | 23.270867% → 4.782034% | 83.388831% → 13.840112% |
| 全27点 | 22.748316% → 4.730710% | 5.475076% → 3.002089% | 22.311435% → 4.089625% |

- afterの最大per-kernel MAPEはRuntime 9.537169% (`trmv`)、Power 7.496426%
  (`syr`)、Energy 13.840112% (`trmv`)。平均だけを下げるfitではなく、この最大値を
  明示的に抑えたため、copyのRuntime/Powerは悪化したが全カーネルの偏りは大幅に縮小した。
- 主な係数変化: `bw` 3987.135078→3793.608582 GB/s、`mv_xthread`
  148.413198→151157.757789、`mv_xl1` 3.586436→1.190408、`mv_xs1`
  0.0000454→1.829441、`mv_xtri` 0.0001775→0.064024、`mv_xtri_exp`
  -1.000000→-0.392578。全係数は`calibration/coefficient_comparison.csv`に保存した。
- native静的監査は6/6モデルが表示丸めのみで、FLOP MAPE 0.000077%、MOP MAPE
  0.000090%、実質的なmismatch 0件。calibration 6秒、cached-model再予測6秒、
  prompt/completion tokenはいずれも0。
- archive: `results/julia_general6_calibration_53990.tar.gz`
- 展開結果: `results/julia_general6_calibration_53990/`
- archive SHA-256:
  `a162f35335a1b9e45d2ff2133062941feb227db7ff4e23d07e603ae7f4ffd922`

## 2026-12-10 MI300A Julia-direct 残り25モデル生成・31モデルbalanced calibration

- 対象は既存6モデルに、regular 12モデルとLULESH 13成分を加えた31モデル。
  Julia直接経路のみで、CG/XSBench/FMOおよびJLIR+LLMは対象外とした。
- 追加25モデルは、6カーネルで採用した同じ一般instructionを使用した。5生成archiveの
  6 promptはファイル別SHA-256が一致し、対象カーネル名、固定`1024`、期待FLOP/MOPを
  追加していない。LULESHでは既存の一般application contextにある配列型・domainを使い、
  driver launch extentを生成器へ伝播した。
- 最終採用生成job: `54003`（6/6）、`54004`（6/6）、`54018`（5/7）、
  `54019`（6/6）、`54023`（54018の不足2件、2/2）。追加25モデルは25/25、既存6を
  合わせて31/31を構文解析できた。生成試行はretry込み27件である。
- `54026.pbs`はJulia関数名の末尾`!`が1モデル名に残り、ASPEN parserが拒否したため
  不採用。FLOP/MOP等の意味を変えない既存の一般サニタイザを最終統合へ適用し、
  `integrateStress!`から`integrateStress`への1変更をJSONL監査へ記録した。
- 最終job: `54027.pbs`、状態`SUCCESS`、commit
  `dd15ac2ce45cc2fff000d0e6f84a7811b40c7458`。137 train点でType別共有係数を学習し、
  117 target点は学習に使わず予測評価だけに使用した。
- calibration前から後への全117点MAPEは、Runtime `71.086987% -> 23.289274%`、
  Power `52,506,534.793617% -> 3.657384%`、Energy `57.625133% -> 23.443407%`。
  Power baselineの異常値は、未calibration Type5でstencil_3d runtimeがほぼ0となり、
  rate特徴量が発散したためである。
- 追加25モデルの90 target点では、Runtime `90.993870% -> 27.260574%`、
  Power `68,258,494.331075% -> 3.883610%`、Energy `73.685785% -> 27.063984%`。
- calibration後の最大per-kernel MAPEはRuntime `83.986199%`
  (`lulesh_acc_final_force`)、Power `14.723588%` (`trmm`)、Energy `83.872296%`
  (`lulesh_acc_final_force`)。Type7 runtimeは13成分共通の非負minimax fitだが、
  gather/scatter系とdense系を1式で両立できず、LULESHの一部は大きな残差が残った。

| kernel | points | runtime | power | energy |
|---|---:|---:|---:|---:|
| gelu | 7 | 12.866% | 0.212% | 12.948% |
| gemm | 3 | 21.301% | 3.963% | 15.969% |
| laplace | 3 | 1.495% | 0.246% | 1.253% |
| lulesh_acc_final_force | 3 | 83.986% | 1.574% | 83.872% |
| lulesh_accelerationForNode | 3 | 15.378% | 8.605% | 12.573% |
| lulesh_applyAccelerationBoundaryConditionsForNodes | 3 | 10.729% | 11.189% | 23.176% |
| lulesh_calcKinematicsForElems | 3 | 38.273% | 8.010% | 48.742% |
| lulesh_calcMonotonicQGradientsForElems | 3 | 55.738% | 7.148% | 43.991% |
| lulesh_calcPositionForNodes | 3 | 16.729% | 9.862% | 18.856% |
| lulesh_calcStrainRates | 3 | 13.522% | 10.981% | 7.116% |
| lulesh_calcVelocityForNodes | 3 | 11.958% | 3.868% | 13.300% |
| lulesh_collect_final_force | 3 | 82.709% | 2.260% | 82.375% |
| lulesh_fb | 3 | 51.247% | 12.652% | 45.087% |
| lulesh_fill_sig | 3 | 13.326% | 3.853% | 17.760% |
| lulesh_hgc | 3 | 81.646% | 0.479% | 81.734% |
| lulesh_integrateStress | 3 | 79.541% | 7.032% | 80.980% |
| relu | 7 | 12.706% | 0.072% | 12.696% |
| softmax | 7 | 12.203% | 0.104% | 12.303% |
| spmm | 3 | 0.135% | 0.999% | 1.034% |
| spmv | 3 | 1.637% | 0.583% | 1.574% |
| stencil_1d | 5 | 0.160% | 0.063% | 0.208% |
| stencil_2d | 3 | 3.699% | 0.194% | 3.859% |
| stencil_3d | 4 | 72.806% | 1.545% | 72.386% |
| symm | 3 | 7.529% | 5.216% | 9.318% |
| trmm | 3 | 41.755% | 14.724% | 33.946% |

- 静的監査は31モデル中`EXACT=1`、表示丸めのみ`24`、実質mismatch `6`、error `0`。
  全体FLOP MAPE `0.467936%`、MOP MAPE `2.170163%`。実質不一致は次の通り。
  `calcKinematicsForElems`はFLOP `2.952006%`、`fb`はFLOP `0.125255%`、
  `hgc`はFLOP `2.698178%`、`integrateStress`はFLOP `8.728074%` / MOP
  `27.272586%`、`spmv`と`spmm`はFLOP一致 / MOP各`20%`。
- 生成accounting: unique kernel 25、LLM call 154、prompt/output token
  `509,284 / 105,913`、合計615,197 token、LLM記録時間809.984秒、生成command合計
  1,914.206秒。最終cached-model予測・calibration・評価は49秒、token消費0。
- archive: `results/julia_remaining_final_54027.tar.gz`
- 展開結果: `results/julia_remaining_final_54027/`
- archive SHA-256:
  `cc7e5f87b2ec3fd4f9fe11068f9d451634b5b709a91c407888aa0e851b7fd43a`

## 2026-12-10 MI300A AMD SMI 50 ms測定オーバーヘッド

### 目的と測定範囲

- ジョブID: `54053.pbs`
- GitHub / 実行commit: `47494d81fc479f1c696c4dc89f3f813acba2e885`
- GPU/APU: AMD Instinct MI300A、ROCm 7.2.0
- walltime上限: `00:10:00`
- 現行`axpy.hip`は専用CPUスレッドから50 ms周期で
  `amdsmi_get_power_info()`と温度APIを呼ぶ。
- MI300AはCPUとGPUを同一物理ソケットに持ち、AMD SMIのsocket powerはCPUとGPUの
  使用分を合算する。そのため測定スレッド自身のCPU側消費も測定値に含まれる。

低頻度の観測用`amdsmi_get_power_info()`を全条件で500 ms周期に固定し、追加の50 ms
ポーリングを無効、powerのみ、power+temperatureの3条件で比較した。各5秒区間の中央3秒を
使い、各処置区間を前後のcontrol区間の平均で補間して熱ドリフトを補正した。各条件6反復。
アイドル状態とAXPY連続負荷状態を別々に測定した。

### 結果

| 状態 | 追加50 ms測定 | socket power差 | 95% CI半幅 | 1 CPU coreに対する追加CPU duty | 1 call CPU時間 |
|---|---|---:|---:|---:|---:|
| idle | powerのみ | +45.190 W | 10.723 W | 1.661% | 830.280 us |
| idle | power+temperature（現行相当） | +55.167 W | 2.762 W | 2.253% | 1126.418 us |
| load | powerのみ | 0.000 W | 0.000 W | 1.475% | 737.718 us |
| load | power+temperature（現行相当） | 0.000 W | 0.000 W | 1.990% | 994.761 us |

load時は全control/処置区間で`current_socket_power=760 W`となり、ソケット電力上限に
張り付いた。したがって0 W差は「測定が無消費」を意味せず、上限下で電力増分を観測できない
ことを意味する。5秒あたりのGPU launch数に対する処置差は、powerのみが
`-0.005426% +/- 0.007479%`、power+temperatureが
`-0.008138% +/- 0.007640%`（いずれも95% CI半幅）だった。現行相当の低下は非常に小さいが、
6反復の区間比較ではCI上限がわずかに0を下回った。

アイドル時の約55 W増加はCPU duty約2.25%だけでは説明しにくく、API呼び出しによる
APU/telemetry系の低電力状態解除も含む測定系全体の効果と解釈する。アイドル差を760 W上限下の
GPU負荷へそのまま加算・減算することはできない。現行のsocket power/energyにはCPU処理と
測定系自身の消費が含まれるため、GPU単体電力とは表記しない。

### 成否と成果物

- `qstat`: 実行中`R`を確認後、完了時は出力なし。
- `ls 54053.pbs`: `overhead_power.csv`、`overhead_calls.csv`、
  `overhead_analysis.txt`、`run_54053.log`、`commit.txt`を確認。
- 制限付きSSHの`tail`は計算ログではなくsandbox補助スクリプトを返したため、成果物を
  `scp`で回収して直接検証した。
- 実行ログ末尾: `POWER_OVERHEAD_BENCHMARK_SUCCESS`、
  `POWER_OVERHEAD_JOB_SUCCESS`。
- ローカル成果物: `results/power_overhead_54053/`

## 2026-12-11 Type0 FLOP-time係数とLULESH restore条件の再評価

### 実行と修正

- モデル再生成: `54083.pbs`、commit `25b67264051fcf7cde02977e3e92bd6a23542b6d`。
  Type0 6 + LULESH 13の19モデルを生成し、19/19がAspenでparse可能だった。
  FLOP/load/storeの最大APE 10%以下を採用条件とし、再生成モデル6、検証済みfallback 13を採用した。
- 初回評価`54085.pbs`はrestore用HIPマクロのcompile failureと不完全測定を誤ってSUCCESS扱いしたため無効。
- 再評価`54087.pbs`、commit `7605492257dfdad90a4e72d2318085085e7e9ee9`。
  LULESH 13 x 7点の測定とType0評価は完了したが、LULESH Type0倍率ルート監査で停止した。
- LULESH継続評価`54089.pbs`、commit `794af6ba604a98f5b6581a1cf4bbd567b64f92da`。
  `54087`の測定を再利用し、Type0 FLOP-time補正後にLULESH共通倍率を適用して成功した。
- restore対象は`collect_final_force`、`applyAccelerationBoundaryConditionsForNodes`、
  `calcVelocityForNodes`、`calcPositionForNodes`、`calcStrainRates`。runtimeはkernel-only HIP event、
  powerは`ENVELOPE_INCLUDES_RESTORE`とした。

### Type0 6カーネル

- runtime式: `bytes / bw + flops * type0_flop_time`
- `bw = 4380.039165811908 GB/s`
- `type0_flop_time = 0.35822279790621336 ms/GFLOP`
- softmaxは`a[0]`を削除して1 load/elementとした。変更後の再実測は行っていないため、
  softmaxのMAPEは旧実測値に対する参考比較である。

| kernel | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|
| axpy | 4.627% | 0.809% | 4.170% |
| copy | 8.953% | 1.753% | 7.508% |
| dot | 4.529% | 1.417% | 3.425% |
| softmax（旧実測参照） | 9.558% | 0.047% | 9.610% |
| gelu | 9.465% | 0.012% | 9.474% |
| relu | 9.085% | 0.916% | 8.417% |
| 全体 | 7.703% | 0.826% | 7.101% |

旧単一bw結果は全体runtime/power/energy `18.073% / 0.824% / 17.754%`であり、
runtimeは10.370 point、energyは10.653 point改善した。

### LULESH 13カーネル

- LULESH Type0共通倍率: `1.0308737888750144`
- 全体runtime/power/energy MAPE: `24.422% / 5.674% / 22.719%`
- 旧結果`26.380% / 6.082% / 23.426%`から、それぞれ
  `-1.958 / -0.408 / -0.707` point。

| kernel | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|
| fill_sig | 3.296% | 3.132% | 1.598% |
| integrateStress | 18.423% | 4.594% | 14.514% |
| acc_final_force | 79.377% | 6.981% | 77.928% |
| hgc | 32.638% | 0.250% | 32.476% |
| fb | 13.577% | 3.497% | 10.701% |
| collect_final_force | 82.313% | 6.434% | 81.158% |
| accelerationForNode | 4.788% | 6.020% | 5.400% |
| applyAccelerationBoundaryConditionsForNodes | 5.758% | 11.248% | 5.885% |
| calcVelocityForNodes | 16.268% | 5.958% | 17.360% |
| calcPositionForNodes | 17.832% | 7.606% | 15.471% |
| calcKinematicsForElems | 4.651% | 2.639% | 5.670% |
| calcStrainRates | 19.017% | 6.577% | 18.208% |
| calcMonotonicQGradientsForElems | 19.545% | 8.823% | 8.983% |

Type0-route 5カーネルは概ね改善したが、Type7の`acc_final_force`と
`collect_final_force`が約79--82%残り、LULESH全体誤差を支配する。
`applyAccelerationBoundaryConditionsForNodes`のpowerはrestore envelopeにより旧測定の
平均約2.00倍となり、power MAPEは11.248%へ悪化した。

### 成果物

- `results/type0_lulesh_regeneration_54083/`
- `results/type0_lulesh_restored_54087/type0/`
- `results/lulesh_continuation_54089/lulesh/`

## 2026-12-11 Julia Type2三角アクセス項の再校正

### 実行条件

- ジョブID: `54096.pbs`（mcrp、walltime上限30分、`SUCCESS`）
- GitHub / 実行commit: `513ac9fac3df911886dc27306359283824e31b2d`
- `54051.pbs`のJulia直接モデル、学習・予測検証実測を再利用し、モデル生成と実測は
  やり直していない。
- Type2の旧4項へ、Aspen execute blockの並列度が`n^2(n+1)/2`または
  `n^2(n-1)/2`に一致するときだけ有効な一般係数`mm_xtri`を追加した。カーネル名による
  分岐はない。GEMMでは0、TRMMでは上三角領域、SYMMでは上下三角領域に作用する。
- ネイティブ`gpu_runtime_prediction`をSirius上で再コンパイルし、直接計算ではなく
  cached Aspen modelのネイティブ予測経路で検証した。

### 校正係数と結果

Type2の共有5係数は次の通り。

| 係数 | 値 |
|---|---:|
| `mm_xl1` | 0.16008022933501564 |
| `mm_xln` | 0.4255407481505813 |
| `mm_xs` | 134.35710865705914 |
| `mem_xstream` | 0.0013631237728759515 |
| `mm_xtri` | 1.0594194633853888 |

学習点のruntime MAPEはGEMM `2.284%`、SYMM `1.344%`、TRMM `2.284%`。
未学習の予測検証点では次の結果となった。

| kernel | 旧runtime MAPE | 新runtime MAPE | 新power MAPE | 新energy MAPE |
|---|---:|---:|---:|---:|
| gemm | 21.301% | 0.653% | 4.297% | 4.801% |
| symm | 7.529% | 0.796% | 3.109% | 3.672% |
| trmm | 41.755% | 8.506% | 5.462% | 3.701% |

全117予測検証点のruntime / power / energy MAPEは
`13.224% / 3.971% / 13.432%`。`54051`の
`14.779% / 4.253% / 14.638%`から全指標が改善した。静的監査は係数変更前と同じで、
31モデル中`EXACT=1`、表示丸めのみ`24`、mismatch `6`、error `0`、FLOP MAPE
`0.395537%`、MOP MAPE `1.290403%`。

予測・再校正・静的監査は52秒、LLM token消費は0。611ファイルのSHA-256を回収後に
全件照合し、すべて一致した。

### 成果物

- 結果: `results/julia_type2_triangular_54096/`
- 実行ログ: `results/julia_type2_triangular_54096/logs/job.log`
- MAPE: `results/julia_type2_triangular_54096/evaluation/mape_summary.csv`
- 問題サイズ別結果: `results/julia_type2_triangular_54096/evaluation/per_size.csv`
- machine model: `results/julia_type2_triangular_54096/machine_model/amd_mi300a.aspen`
- archive: `results/julia_type2_triangular_54096.tar.gz`
- archive SHA-256:
  `5b587e69684bb3b38cb60cb20cdfa692765acc702872de3167a6468f3813fb22`

## 2026-12-11 Julia Type2共有4係数の再評価

5係数版の過適合懸念を避けるため、独立した`mm_xtri`を削除し、既存の
`mem_xstream`を`extra_stream_access + triangular_access`へ共有した。三角領域の検出は
Aspen execute blockの並列度に基づき、カーネル名による分岐はない。

- ジョブID: `54102.pbs`（mcrp、`SUCCESS`）
- 実行commit: `aa86412af6ed4c61640307c279bb38676e0cdbab`
- 再利用入力: `54051.pbs`のJulia直接モデルと学習・予測検証実測
- 共有Type2係数: `mm_xl1=1.3500311979441904e-13`、
  `mm_xln=0.5899970108053907`、`mm_xs=165.1511579400467`、
  `mem_xstream=0.870999416361542`
- 再校正・全予測・静的監査: 51秒、LLM token消費0

| kernel | 点数 | runtime MAPE | power MAPE | energy MAPE |
|---|---:|---:|---:|---:|
| all | 117 | 13.671% | 4.061% | 13.777% |
| axpy | 4 | 11.108% | 1.796% | 10.086% |
| copy | 7 | 12.789% | 0.110% | 12.770% |
| dot | 7 | 12.606% | 0.491% | 13.037% |
| gelu | 7 | 12.866% | 0.212% | 12.948% |
| gemm | 3 | 4.603% | 4.866% | 9.735% |
| gemv | 3 | 2.737% | 5.118% | 7.716% |
| laplace | 3 | 5.859% | 0.088% | 5.826% |
| lulesh_acc_final_force | 3 | 39.843% | 1.002% | 40.004% |
| lulesh_accelerationForNode | 3 | 5.929% | 5.116% | 8.683% |
| lulesh_applyAccelerationBoundaryConditionsForNodes | 3 | 31.426% | 11.532% | 24.736% |
| lulesh_calcKinematicsForElems | 3 | 45.954% | 26.706% | 32.340% |
| lulesh_calcMonotonicQGradientsForElems | 3 | 42.402% | 2.100% | 45.001% |
| lulesh_calcPositionForNodes | 3 | 19.691% | 6.511% | 24.371% |
| lulesh_calcStrainRates | 3 | 9.689% | 7.855% | 2.397% |
| lulesh_calcVelocityForNodes | 3 | 6.331% | 6.736% | 7.412% |
| lulesh_collect_final_force | 3 | 46.060% | 3.079% | 44.254% |
| lulesh_fb | 3 | 1.476% | 8.611% | 9.835% |
| lulesh_fill_sig | 3 | 12.366% | 15.312% | 0.921% |
| lulesh_hgc | 3 | 20.207% | 10.255% | 28.433% |
| lulesh_integrateStress | 3 | 30.567% | 8.121% | 36.394% |
| relu | 7 | 12.706% | 0.072% | 12.696% |
| softmax | 7 | 12.203% | 0.104% | 12.303% |
| spmm | 3 | 0.135% | 0.999% | 1.034% |
| spmv | 3 | 1.637% | 0.583% | 1.574% |
| stencil_1d | 5 | 0.160% | 0.063% | 0.208% |
| stencil_2d | 3 | 3.531% | 0.186% | 3.383% |
| stencil_3d | 4 | 2.861% | 0.038% | 2.855% |
| symm | 3 | 7.355% | 2.977% | 7.630% |
| syr | 3 | 4.125% | 8.355% | 6.254% |
| trmm | 3 | 15.438% | 8.552% | 8.289% |
| trmv | 3 | 9.537% | 8.860% | 14.737% |

5係数版`54096`より全体runtime MAPEは`13.224%`から`13.671%`へ0.447 point
上がるが、係数を1個減らした上で、旧4項版`54051`の`14.779%`より1.107 point低い。
Type2 runtime MAPEはGEMM `4.603%`、SYMM `7.355%`、TRMM `15.438%`。

静的監査は31モデル中`EXACT=1`、表示丸めのみ`24`、mismatch `6`、error `0`。
FLOP MAPE `0.395537%`、MOP MAPE `1.290403%`で、611ファイルのSHA-256は全件一致。

### 成果物

- 結果: `results/julia_type2_four_coefficient_54102/`
- MAPE: `results/julia_type2_four_coefficient_54102/evaluation/mape_summary.csv`
- 問題サイズ別結果: `results/julia_type2_four_coefficient_54102/evaluation/per_size.csv`
- machine model: `results/julia_type2_four_coefficient_54102/machine_model/amd_mi300a.aspen`
- 実行ログ: `results/julia_type2_four_coefficient_54102/logs/job.log`
- archive: `results/julia_type2_four_coefficient_54102.tar.gz`
- archive SHA-256:
  `a8168df43c82c223c03679d4dda4630701f244a8f8422df4a0abd61fde7ece13`

## 2026-12-11 XSBench：正しいapp model＋旧共通係数の凍結再予測

- Sirius job: `54103.pbs`（`SUCCESS`、walltime 10分、実所要時間 8秒）
- 実行コミット: `3f308feefe2d95f2bc9472e5b9869c086d2462a8`
- app model: job 53759で再生成・検証したXSBenchモデルを無変更で使用（SHA-256 `0d922b69af0f08589d435cdd543ca3a0f90fd6391297ec718906408e9f5002af`、変更は問題サイズ `param n` の代入のみ）
- runtime係数: job 53700の旧共通係数 `existing:hip:xscg` を凍結使用。XSBench向けType-6再学習なし
- 実測値: job 53615の既存3点を再利用。新規GPU実測なし

| Power係数 | Runtime MAPE | Power MAPE | Energy MAPE |
| --- | ---: | ---: | ---: |
| 旧共通 `hip:xscg` | 26.435684% | 11.907609% | 27.838406% |
| XSBench専用4係数（比較用） | 26.435684% | 18.756318% | 12.251017% |

Runtime APEは、N=`33,554,432`で`19.037603%`、N=`134,217,728`で`24.987619%`、N=`402,653,184`で`35.281829%`。静的モデル精度はFLOP MAPE `4.186162%`、MOP byte MAPE `0.000122%`。結果ファイルのSHA-256 manifestは全件一致。

### 成果物

- 結果: `results/xsbench_frozen_common_54103/`
- MAPE: `results/xsbench_frozen_common_54103/evaluation/mape_summary.csv`
- 問題サイズ別結果: `results/xsbench_frozen_common_54103/evaluation/target_predictions.csv`
- provenance: `results/xsbench_frozen_common_54103/evaluation/model_provenance.json`
- 実行ログ: `results/xsbench_frozen_common_54103/EXECUTION_LOG.md`
- archive: `results/xsbench_frozen_common_54103.tar.gz`
- archive SHA-256: `fd8cc8ae8b648b16edd032b60d00d1bdb0cd8fd43e7357bd2f58fe4bdbd2402f`

## 2026-12-11 JLIR+LLM 3カーネル試行

- Sirius job: `54104.pbs`（mcrp、walltime上限30分、`SUCCESS`）
- 実行コミット: `78ab77b449e1d5e85f41065a9d8fdebab6e23998`
- 対象: `axpy`、`gemv`、`gemm`
- JLIR入力: GH1由来の正本をSiriusへ事前転送した
  `julia_stage_20261209/gh1_original/JLIR/*_kernel.jlir`。ジョブ内でGH1記録値と
  SHA-256を照合し、3件すべて一致した。Sirius上でのJLIR再生成は行っていない。
- 変換: JLIRから実行回数・FLOP・load/store構造を決定論的に抽出し、LLMには
  `julia_memory_access_rules.md`による一般的なメモリアクセス分類だけを依頼した。
  ASPEN出力には一般的な`aspen_rules.md`を使用。カーネル固有の正解値は与えていない。
- 比較条件: job `54102`のMI300A共有4係数machine modelをJulia直接版と
  JLIR+LLM版へ共通適用し、方式別の再校正は行っていない。

| method | kernel | 点数 | runtime MAPE | power MAPE | energy MAPE |
|---|---|---:|---:|---:|---:|
| Julia直接 | axpy | 4 | 11.108% | 1.796% | 10.086% |
| Julia直接 | gemv | 3 | 2.737% | 5.118% | 7.716% |
| Julia直接 | gemm | 3 | 4.603% | 4.866% | 9.735% |
| Julia直接 | 全体 | 10 | 6.645% | 3.714% | 9.270% |
| JLIR+LLM | axpy | 4 | 11.108% | 1.796% | 10.086% |
| JLIR+LLM | gemv | 3 | 2.737% | 5.118% | 7.716% |
| JLIR+LLM | gemm | 3 | 4.603% | 4.866% | 9.735% |
| JLIR+LLM | 全体 | 10 | 6.645% | 3.714% | 9.270% |

3カーネルとも、モデル名を正規化したJulia直接版とJLIR+LLM版のASPEN本文は
SHA-256まで一致した。全10点の表示値に対するFLOP/load/store MAPEはそれぞれ
`0.000066% / 0.000044% / 0.000055%`で、差は予測ツールの科学表記丸めによる。

JLIR+LLMモデル生成は3試行・LLM 18 callで、prompt `18,147` token、output
`4,701` token、合計`22,848` token。LLM処理時間は`59.667 s`、生成コマンドの
合計経過時間は`374.573 s`。結果manifest 139件は全件SHA-256一致。

### 成果物

- 結果: `results/jlir_pilot_three_54104/`
- MAPE: `results/jlir_pilot_three_54104/evaluation/mape_summary.csv`
- モデル比較: `results/jlir_pilot_three_54104/evaluation/model_comparison.csv`
- トークン・時間: `results/jlir_pilot_three_54104/generation_token_time_by_kernel.csv`
- 実行ログ: `results/jlir_pilot_three_54104/logs/job.log`
- archive: `results/jlir_pilot_three_54104.tar.gz`
- archive SHA-256: `2a34cd9fdb8d017ed57ed415cd1f3514533c477c8fc9b8f7366678e63620825b`

## 2026-12-11 SiriusでのJLIR再生成・GH1正本一致確認

GH1へは`ssh gh1`（`ProxyJump Mercury01`）で読み取り接続した。GH1上の
`/home/k43012/jlir_20261211.tar.gz`とSiriusへ配置したアーカイブのSHA-256は
ともに`151c95a654d9ad2b5d226c38a1fb700266b517015d833373af8493f5032b5270`。
GH1のJuliaは1.12.7、JLIR git HEADは
`4251d49d7b323a997a76cf592d388ab87d30aea1`で、アーカイブにはGH1作業木の
未コミット修正も含まれる。

GH1の`kernel_to_jlir.sh`と同じ`--project`、`jlir_opt.jl`、`--format jlir`、
`-o OUTPUT INPUT`の順序で、axpy・gemv・gemmをSirius上で再変換した。

- `54107.pbs`: `FAILED`。アーカイブにはGH1のJulia depotが含まれず、通常の
  precompileが`KernelAbstractions`のソース不足で停止した。
- `54108.pbs`: `SUCCESS`。depotを持ち込まず、`--compiled-modules=no`と
  `JULIA_PKG_PRECOMPILE_AUTO=0`だけを追加した。変換ロジックと出力引数は変更なし。
- 実行コミット: `88e6b60242acaeb2309625f2cc812a25155cd95e`

| kernel | GH1 bytes | Sirius bytes | GH1 SHA-256 | Sirius SHA-256 | byte一致 | diff行 |
|---|---:|---:|---|---|---|---:|
| axpy | 667 | 667 | `f2a47a1b…be3f1` | `f2a47a1b…be3f1` | true | 0 |
| gemv | 946 | 946 | `5a8a2287…cb82` | `5a8a2287…cb82` | true | 0 |
| gemm | 1,446 | 1,446 | `d8bb1767…7d5` | `d8bb1767…7d5` | true | 0 |

3件ともバイト単位で完全一致した。変換時間はaxpy `33.190 s`、gemv
`33.269 s`、gemm `32.866 s`、合計`99.324 s`。結果manifest 32件は全件
SHA-256一致。

### 成果物

- 結果: `results/jlir_reproduce_three_54108/`
- 比較CSV: `results/jlir_reproduce_three_54108/comparison/comparison.csv`
- 再生成JLIR: `results/jlir_reproduce_three_54108/generated/`
- 実行ログ: `results/jlir_reproduce_three_54108/logs/job.log`
- 初回失敗ログ: `results/jlir_reproduce_three_54107/logs/job.log`
- archive: `results/jlir_reproduce_three_54108.tar.gz`
- archive SHA-256: `e0a51f3a7e755a52e958585a75cdc58c0d05daa4a9fc13480129670c1c3019b1`

## 2026-12-11 JLIR+LLM 18カーネル＋LULESH全体評価

- 最終評価job: `54150.pbs`（mcrp、walltime上限30分、`SUCCESS`、Exit 0）
- 実行コミット: `fbd2cb7d324a011a452b6f55d335350b4bc5cc99`
- 既存のGH1由来JLIRを使用し、この全体評価ではJLIR再生成を行っていない。
- 先行3件はjob `54104`（axpy/gemv/gemm）。残りの成功した生成jobは
  `54131`（copy/dot/softmax/gelu/relu）、`54136`（syr/trmv/symm/trmm）、
  `54138`（stencil_1d/2d/3d/laplace）、`54139`（spmv/spmm）、
  `54149`（LULESH-1）、`54141`（LULESH-2）、`54142`（LULESH-3）。
- job `54112`〜`54115`はOllama 120Bモデルの同時ロードが旧5分上限を超えて失敗し、
  未開始の`54116`〜`54118`は取消した。以後は`OLLAMA_LOAD_TIMEOUT=15m`と事前
  ウォームアップを使用した。
- LULESH-1のjob `54140`と`54144`では、fbのLLM出力が許可外ラベル
  `stride(8)`を返して失敗した。カーネル固有値を与えず、「許可リストとの厳密一致、
  1 access label＋1 data label、stencilには2個以上の異なる近傍load indexが必要」
  という一般的な検証規則4行だけを追加し、job `54149`で5/5成功した。
- machine modelはjob `54102`のMI300A共有4係数版を固定使用し、JLIR+LLM方式専用の
  再calibrationは行っていない。実測もjob `54102`の117点を再利用した。

| kernel | 点数 | runtime MAPE | power MAPE | energy MAPE | FLOP MAPE | load MAPE | store MAPE | 予測時間 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 117 | 13.727% | 4.108% | 13.819% | 0.031663% | 1.282118% | 0.000078% | 18.031 s |
| axpy | 4 | 11.108% | 1.796% | 10.086% | 0.000087% | 0.000016% | 0.000075% | 1.069 s |
| copy | 7 | 12.789% | 0.110% | 12.770% | 0.000000% | 0.000050% | 0.000050% | 1.046 s |
| dot | 7 | 12.606% | 0.491% | 13.037% | 0.000078% | 0.000016% | 0.000050% | 1.047 s |
| gemv | 3 | 2.737% | 5.118% | 7.716% | 0.000057% | 0.000057% | 0.000000% | 0.447 s |
| syr | 3 | 4.125% | 8.355% | 6.254% | 0.000120% | 0.000200% | 0.000139% | 0.448 s |
| trmv | 3 | 9.537% | 8.860% | 14.737% | 0.000120% | 0.000075% | 0.000000% | 0.450 s |
| gemm | 3 | 4.603% | 4.866% | 9.735% | 0.000049% | 0.000070% | 0.000083% | 0.454 s |
| symm | 3 | 7.355% | 2.977% | 7.630% | 0.000049% | 0.000070% | 0.000083% | 0.441 s |
| trmm | 3 | 15.438% | 8.552% | 8.289% | 0.000083% | 0.000068% | 0.000083% | 0.450 s |
| softmax | 7 | 12.203% | 0.104% | 12.303% | 0.000126% | 0.000050% | 0.000050% | 1.027 s |
| gelu | 7 | 12.866% | 0.212% | 12.948% | 0.000066% | 0.000050% | 0.000050% | 1.046 s |
| relu | 7 | 12.706% | 0.072% | 12.696% | 0.000000% | 0.000050% | 0.000050% | 1.050 s |
| stencil_1d | 5 | 0.160% | 0.063% | 0.208% | 0.000077% | 0.000016% | 0.000016% | 0.753 s |
| stencil_2d | 3 | 3.531% | 0.186% | 3.383% | 0.000021% | 0.000036% | 0.000147% | 0.452 s |
| stencil_3d | 4 | 2.861% | 0.038% | 2.855% | 0.000088% | 0.000101% | 0.000118% | 0.605 s |
| laplace | 3 | 5.859% | 0.088% | 5.826% | 0.000120% | 0.000143% | 0.000147% | 0.446 s |
| spmv | 3 | 1.637% | 0.583% | 1.574% | 0.000000% | 25.000000% | 0.000000% | 0.453 s |
| spmm | 3 | 0.135% | 0.999% | 1.034% | 0.000000% | 25.000000% | 0.000000% | 0.454 s |
| lulesh | 39 | 24.161% | 8.828% | 23.569% | 0.094866% | 0.000091% | 0.000114% | 5.892 s |

LULESHの集約値は13構成カーネル×3点＝39点の平均APEである。

| LULESH kernel | 点数 | runtime MAPE | power MAPE | energy MAPE | FLOP MAPE | load MAPE | store MAPE | 予測時間 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fill_sig | 3 | 12.366% | 15.312% | 0.921% | 0.000205% | 0.000108% | 0.000131% | 0.450 s |
| integrateStress | 3 | 30.473% | 7.930% | 36.155% | 0.000052% | 0.000038% | 0.000205% | 0.449 s |
| acc_final_force | 3 | 39.843% | 1.002% | 40.004% | 0.000131% | 0.000033% | 0.000129% | 0.453 s |
| hgc | 3 | 20.151% | 10.125% | 28.276% | 0.000073% | 0.000131% | 0.000195% | 0.450 s |
| fb | 3 | 1.476% | 8.611% | 9.835% | 0.125197% | 0.000075% | 0.000058% | 0.452 s |
| collect_final_force | 3 | 46.060% | 3.079% | 44.254% | 0.000109% | 0.000170% | 0.000129% | 0.459 s |
| accelerationForNode | 3 | 5.929% | 5.116% | 8.683% | 0.000060% | 0.000089% | 0.000129% | 0.453 s |
| applyAccelerationBoundaryConditionsForNodes | 3 | 31.426% | 11.532% | 24.736% | 0.000000% | 0.000000% | 0.000000% | 0.453 s |
| calcVelocityForNodes | 3 | 6.331% | 6.736% | 7.412% | 0.000102% | 0.000044% | 0.000129% | 0.446 s |
| calcPositionForNodes | 3 | 19.691% | 6.511% | 24.371% | 0.000101% | 0.000044% | 0.000129% | 0.457 s |
| calcKinematicsForElems | 3 | 48.251% | 28.850% | 34.353% | 1.106998% | 0.000172% | 0.000107% | 0.455 s |
| calcStrainRates | 3 | 9.689% | 7.855% | 2.397% | 0.000060% | 0.000107% | 0.000039% | 0.453 s |
| calcMonotonicQGradientsForElems | 3 | 42.402% | 2.100% | 45.001% | 0.000175% | 0.000172% | 0.000107% | 0.461 s |

モデル生成は31件、LLM 187 call、prompt `244,929` token、output `66,733`
token、合計`311,662` token。LLM応答時間合計は`606.523 s`、各生成コマンドの
経過時間合計は`2,711.491 s`。117点の予測コマンド時間合計は`18.031 s`。
`per_size.csv`から全MAPEを独立再計算し、集計CSVとの差は0だった。31モデル、
117点、548ファイルのSHA-256を確認し、全件一致した。

### 成果物

- 結果: `results/jlir_full_final_54150/`
- 主表: `results/jlir_full_final_54150/evaluation/mape_summary_main.csv`
- LULESH内訳: `results/jlir_full_final_54150/evaluation/mape_summary_lulesh_components.csv`
- 問題サイズ別結果: `results/jlir_full_final_54150/evaluation/per_size.csv`
- カーネル別生成token/time: `results/jlir_full_final_54150/generation_token_time_by_kernel.csv`
- カーネル別予測時間: `results/jlir_full_final_54150/timings/prediction_time_by_kernel.csv`
- 実行ログ: `results/jlir_full_final_54150/logs/job.log`
- archive: `results/jlir_full_final_54150.tar.gz`
- archive SHA-256: `7afd3c722a7f950d95604297181e7300511cd7768a0d26eb9a6ab511cd6d2b5b`

## 2026-12-11 GH1 native routeによるXSCG/FMO JLIR+LLM評価

GH1で実際に使われたJLIRとドライバ経路をSirius上で再現した。GH1のAspen
application modelは再利用せず、生成後モデルも直接編集していない。FMOではGH1と
SHA-256一致する短いmemory-classification instructionを使用した。XSCGはGH1正本の
決定論的ドライバ経路であり、この短いinstructionを消費しない。

| group | job | 生成 | 点数 | runtime MAPE | power MAPE | energy MAPE | FLOP MAPE | MOP MAPE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XSBench | `54202.pbs` | 1/1 | 3 | 3.495% | 1.221% | 2.231% | 3.542% | 0.000122% |
| CG | `54202.pbs` | 5/5 | 15 | 22.137% | 8.220% | 19.283% | 0.000103% | 0.000081% |
| FMO | `54214.pbs` | 6/6 | 6 | 28.030% | 22.320% | 16.555% | 0.026892% | 0.000056% |

type監査は全件一致した。XSBenchはruntime type 6/power type 8、CG stencilは
type 3/9、CGの残り4カーネルはtype 0/9、FMO 6件はtype 8/10だった。負の予測は
なく、全24点が有効。XSCG生成はLLM 24 call、合計38,782 token、LLM 70.914 s、
コマンド492.887 s。FMO生成はLLM 30 call、合計86,021 token、LLM 123.831 s、
コマンド327.078 s。

FMOの先行job `54205.pbs`では設定JSONにある`logical_threads`がGH1ドライバの
内部`info`辞書へ転送されず、3モデルが1 thread扱いになった。カーネル固有の値や
規則は追加せず、既存caller metadataをJSON IR生成前に一般的に転送する修正
`13da9f4`を入れ、`54214.pbs`で再生成した。最終モデルのlogical threadsは設定値と
一致し、typeと静的計数も再確認した。

### 成果物

- XSCG: `results/native_route_jlir_llm_xscg_54202/`
- FMO: `results/native_route_jlir_llm_fmo_54214/`
- XSCG archive SHA-256: `405887e1870de505c21856afdfec8bf94ffa8c43bc3a83480bdb0eb56c480fb6`
- FMO archive SHA-256: `6057bbd9ea3651676a7be5dd459cd38f3b76835ae7221f90b718fdc4732002bc`

## 2026-12-11 Sirius Julia→JLIR GH1一致監査

Julia 1.12.7、GH1で保存したJLIRツール（archive SHA-256
`151c95a654d9ad2b5d226c38a1fb700266b517015d833373af8493f5032b5270`）を用い、
Sirius計算ノード上で12件を再変換した。

| group | job | byte一致 | 不一致 |
|---|---|---:|---|
| FMO | `54224.pbs` | 6/6 | なし |
| XSCG | `54225.pbs` | 4/6 | `cg_dot_partial`, `cg_reduce_partial` |

XSCGの2件は変換の非決定性ではなく、入力世代の不一致である。GH1の対応JLIRは
2026-12-02生成、現在のJuliaファイルは2026-12-03更新。旧JLIRは連続8要素chunk、
現在のJuliaは`output_index + k * output_count`のstrided reductionであり、Siriusの
再生成結果は現在のJuliaソースを正しく反映した。残る4件とFMO 6件はbyte単位で
一致し、diffは0行だった。

### 成果物

- FMO監査: `results/native_julia_to_jlir_audit_fmo_54224/`
- XSCG監査: `results/native_julia_to_jlir_audit_xscg_54225/`
- FMO archive SHA-256: `94b6046f1f9ef4328dec493feb636cb67654cb0bb70caf9eba0b3fa1aa61c8bf`
- XSCG archive SHA-256: `a47c2317456fc9d8bec09094be67711babc891df339c5459e79e793120f40639`
