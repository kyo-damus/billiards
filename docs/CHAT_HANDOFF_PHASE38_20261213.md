# 修士研究・チャット引き継ぎ Phase38（2026-12-13）

## 0. 最優先で読むこと

この文書は2026-12-13時点の引き継ぎ正本。旧Phase15の引き継ぎや
RESEARCH_CONTEXTの古い節は経緯であり、現状を示さない。
リポジトリ: https://github.com/kyo-damus/billiards
最新作業ブランチ: phase38-kick-recovery-integration-v1
GitHub上にPhase38のソース・テスト・設計文書が存在することを確認済み。
DGX上のPhase38のpull、テスト、対戦結果は未報告。成功とみなさない。
次は下記のPhase38 smoke。Phase37bの診断は既に終了している。

読む順序:
1. docs/CHAT_HANDOFF_PHASE38_20261213.md（本書）
2. docs/PHASE38_KICK_RECOVERY_INTEGRATION.md（現行実装と実行コマンド）
3. docs/PHASE37_LEGAL_SHOT_RECOVERY.md、docs/PHASE36_GUARDED_VALUE_ABLATION.md、
   docs/PHASE35_ROOT_FOUL_GUARD.md、docs/PHASE34_BIH_INTEGRATION.md
4. docs/RESEARCH_CONTEXT.md、README.md、関連ソースとテスト。
最新HEADは再確認すること。前のチャットが途中で切れても、GitHubの実際のコードと
ユーザーの最新実行ログを優先する。

## 1. 研究目的・変更しない方針

- 9-ballにおける戦術選択（Macro）と連続ショット制御（Micro）の階層型強化学習。
  FastFizによる物理シミュレーションを利用する。学習済みWorld Model/MuZeroではない。
- Macro: 戦術・対象球・ポケット・必要なら手球停止領域の候補生成、
  上位方策（Macro Policy）の事前確率、MCTSによる探索、状態価値関数 V(s)。
  行動価値関数 Q(s,a) の学習とMCTSの経験的なedge Qを区別する。
  選択済み行動の学習Qを未実行候補の教師とみなさない。
- Micro: Goal-conditioned SAC。既存v3はMacro状態72D、Goal36D、入力108D、
  動作5D（速度、方位角、仰角、撞点x/y）。旧2球/2Dモデルと混同しない。
- DIRECT_ATTACK、POSITION_ATTACK（指定入球・停止領域・次球への接続）、
  SAFETY、BREAK、PUSH_OUT等の現行実装とルールを保持する。
  POSITION_ATTACKは物理試し撞きから停止領域を生成する方式も使用。
  Microがその停止位置を再現できることは別問題。
- 複数ラック先取、原則race-to-9、交互ブレイク、WPA参照の3ボールルール、
  プッシュアウト等。完全WPA準拠とは断言しない。
- 自己対戦→MCTS訪問分布を用いた上位方策学習→試合勝敗に基づく手番視点の
  終端MCリターン（+1/-1、gamma=1）でQ/V回帰→必要に応じMicro更新→次反復。
  交互更新であり同時勾配学習ではない。完了試合だけを終端リターン教師に使用。
- 実験では固定要因と変更要因を分離し、同一盤面・ペア対戦・未使用seedを活用。
  既存モデル、旧実験、バックアップを保護。小さな修正→関連テスト→smoke→
  必要な規模の対戦を優先。漫然と診断だけを繰り返したり、大規模再学習を
  先行させたりしない。大規模学習・独立比較・修論の考察まで完成させる。
- 報酬、価値推定、戦術分割、Position Attack、Micro精度/ネットワーク規模、
  MCTS予算、実装ミスなどは順番に検証する。根拠なしにモデル大型化しない。
  先行研究Chen & Li (2019) Macro and Micro Reinforcement Learning for Playing
  Nine-ball Pool、Smith (2007) PickPocket、Kim et al. (2022) SCOOT等を
  必要に応じて参考にするが、同じ手法の再現と主張しない。

## 2. 主要チェックポイント（DGX側。上書き禁止）

共通Micro:
artifacts/runs/phase28a_micro_frozen_break_lr1e-4_100000_v1/micro_sac_5d.pt
SHA256 c460757309fde1c0eeffa73ba5acde617bf2efc276da621ec4896cc02070505e

C/Cprime共通Macro Policy:
artifacts/runs/phase28b_macro_fixed_micro100k_512_v1/iteration_000/macro_policy_v3.pt
SHA256 b139fb846ac8e92f5df2b441d9100106a4a8caa70562f58dd2127f537fd2ced4

Cの状態価値ネットワーク:
artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/iteration_003/qv/state_v_v3.pt
SHA256 890e1cd515d1972b04966caea39019bbb758ad57be1521365a7df0e69780396a

Cprime (C′) の状態価値ネットワーク:
artifacts/runs/phase31_value_only_64x2_v1/iteration_001/qv/state_v_v3.pt
SHA256 3743d650f09644ab7603133fdafbae7c733ec16da986c2b19b07f9f9fd7a9533

学習manifest:
artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/run_manifest.json
ラック分割: artifacts/rack_layout_splits/phase28a_micro_eval_v1.json
Cは暫定基準として使用、C′も保存。C′はCから状態価値関数のみ64試合×2反復
追加更新したもの。CをPhase29最終Macro Policyまで更新したモデルと混同しない。
他のA〜D構成の厳密な定義は比較config・_variant_modelsを参照。

## 3. 大規模学習から現状まで（ユーザー報告の実験結果）

Phase28a: BREAKを固定しMicroを100,000 steps学習（lr=1e-4）。
Phase28b: 固定Microで512試合のMacro学習。
Phase29: 固定Microで512試合×4反復（予定/収集総数2048、全試合完了とは区別）。
途中停止例 iteration_002 seed=1422808, rack_shot_limit, 359 shots,
rack_wins=[7,2], physics_failure=None。
初期モデルとの対戦で学習後58勝5敗（ゼミで報告した勝敗。母数・未完了は元summary参照）。
Phase31: A〜Dの比較により状態価値関数が重要と判明。C′は追加学習後、
Phase31の新規対戦32ペアでC 55勝、C′ 9勝という大きな性能差。
状態価値MSE（各runのvalidation matchで同じ盤面を評価）:
| dataset | C | C′ |
|---|---:|---:|
| Phase29 iter3 (51131 shots) | 0.5291 | 0.5464 |
| Phase31 iter0 (7260 shots) | 0.6376 | 0.6643 |
| Phase31 iter1 (7067 shots) | 0.4989 | 0.4790 |
最新の検証データでのMSE改善は旧データ・対戦性能の改善を保証しない。
iter1で範囲外予測 abs(V)>1 はC 5.7%、C′ 14.5%。MCTSではclipあり。

Phase31同一盤面診断:
- C勝利試合の16局面中7局面でC/C′の最終選択が異なる。
  同一候補・同一prior、全16局面再現、物理失敗0。
- 異なる7局面でCはファウル0、対象球入球4、C′はファウル3、対象球入球1。
- C′のdepth1は7局面でファウル1、depth2では3。Cは1→0。
  深さ2で相手の応手も評価されるが、相手が弱いショットを打つとの予測等で
  ファウルが過大評価され得る。3局面の2-ply監査でC′の順位反転2件。
  Qは初回Vと深い応手のバックアップを混合。手番符号・配置後状態に注意。
  これらは失敗選択された局面で、敗因の完全な因果証明ではない。
- 手球自由配置監査3局面（凍結モデル）: 従来0合法指定入球、幾何1、
  物理結果を見て選ぶoracle2。CPU/GPU集計一致。
  oracleはそのまま実用方策ではない。
- 主要問題: 相手の手球自由配置/応手を適切にモデル化できない可能性、
  価値推定の較正不足、反則情報が最終選択へ直接反映されないこと。
  Microの入球・停止位置制御不足も別の課題。

Phase34（phase34-bih-geometry-integrated-v1）:
- 幾何学的手球配置を実対戦とMCTSに導入。Cで1ペアは従来2勝、
  C′で1ペアは改善側2勝。小サンプルで勝率は確定しない。
- Phase31のスクラッチ3局面再現: legacy 3/3→geometry 2/3。
  1690324:190 はDIRECT_ATTACKからSAFETYへ変更し回避。
  1690522:197, 1690144:40 は残留。両方で合法候補は3つずつ存在。
  MCTS最終選択は訪問回数優先、同数ならQ、次にprior。
  反則候補を選ぶことは単なる候補不足ではないと確認した。

Phase35（phase35-root-foul-guard-v1）:
- root_foul_guard（既定OFF）。物理実行済み候補のfoulを保存し、確認済み
  合法・実行可能なroot候補がある場合のみ最終選択をその中に限定。
  ない場合は従来選択へfallback。PUCT/訪問/Q/モデル自体は変更しない。
  意図的ファウルを排除する制約でもあり、最適性は未証明。
- 上記3局面: geometryのみ2スクラッチ→guard付き0。探索訪問は一致。
- 実験A C′同士・幾何配置共通・guardのみ差、8ペア16試合:
  OFF 6勝/2422 shots/549 fouls/210 scratches/382 legal target pots、
  ON 10勝/2576/287/28/526。guardによる反則回避313回。
- 実験B 元のC(legacy・guardなし) vs C′(geometry・guardあり):
  C 12勝/2567/466/155/445、C′4勝/2694/344/54/555。
  変更要因が複数あり、合法率改善と勝率改善を混同しない。
- run: phase35_Cprime_guard_only_1pair_v1, phase35_Cprime_guard_only_8pairs_v1,
  phase35_C_vs_Cprime_guard_8pairs_v1。

Phase36（phase36-state-v-guarded-ablation-v1）:
- CとC′ともにgeometry・guard ON、Micro/Policy/探索/ルール同一、Vのみ差。
  8ペア16試合完了: C9勝、C′7勝。C 2587 shots/278 fouls/32 scratches/
  514 legal target pots、C′2718/341/39/614。
  以前の55対9との差は縮まったが、seedと設定が異なるため因果・統計的優位性は未確定。
- guard active合計4686 shotsでfoul 0。fallback合計619 shotsはすべてfoul。
  選択戦術別内訳: DIRECT_ATTACK 583、SAFETY 31、BREAK 5。
  POSITION_ATTACKは206選択中foul0だが停止領域の精度を保証しない。
- BREAKのillegal_breakは152/222（68.5%）。foulと別の3ボール要件の問題。
- run: phase36_C_vs_Cprime_both_guarded_8pairs_v1。

Phase37（phase37-legal-shot-recovery-v1）:
- Phase36の非ブレイクguard fallback foulから各モデル16局面、計32局面を抽出
  （seed 37001、母集団C273/C′341）。元のショットを再現。
  各方式最大24試行: Micro局所補正は4/32で合法発見、geometry直狙い8/32、
  union8/32、未解決24。物理不成立は193+280=473（いずれもnative precondition=128,
  placement=0、キュー干渉）。物理非実行とゲーム上の反則は別。
- run: phase37_legal_shot_recovery_32boards_v1。

Phase37b（同じブランチ、最新のDGX確認済み結果）:
- 同じ32局面で鏡映を用いる1クッションキック最大48試行、
  キュー干渉回避の仰角等の調整最大24試行を比較。
- キック: 1524試行、384不成立、24/32でイベント確認済み合法キック発見、
  合法対象球入球6/32、合法手番維持またはラック獲得8/32。
- 干渉回避: 367試行、81不成立、合法発見2/32。新規解決0。
- 以前未解決の24局面のうち16解決、union24/32 (75%)、残り8。
  直接中心経路の遮蔽31/32（幾何プロキシ、あらゆる直接経路が不可能とは言わない）。
- run: phase37b_kick_clearance_32boards_v1。
  失敗選択された開発盤面における候補集合のcoverage。学習済みpolicyの成功率や
  独立評価の勝率ではない。キックと通常攻撃では異なる経路を生成する必要がある。

## 4. 最新Phase38：実装済み、DGX未検証

ブランチ phase38-kick-recovery-integration-v1 はPhase37から分岐済み。
現行コード確認箇所:
- src/game/nine_ball_kick_recovery.py
- src/game/nine_ball_mcts_v3.py
- src/game/nine_ball_mcts_agent.py
- scripts/experiments/eval_phase35_root_foul_guard.py
- tests/unit/game/test_nine_ball_kick_recovery.py
- tests/unit/game/test_nine_ball_mcts_v3.py
- tests/pipelines/evaluation/test_phase35_root_foul_guard.py

実装の意味:
- kick_recoveryは既定OFF、root_foul_guardが必要。
- 通常のMCTS終了後、非ブレイクのrootに確認済み合法候補がない場合のみ
  最大48の鏡映キック候補を物理試行。実際に手球が的球接触前にクッションに
  接触し、ルール上合法なものから最大4候補（ラック勝利、対象球入球、
  手番維持、生成順で順位付け）。
- 新しい明示的ショット候補だけでMCTSをやり直す。root priorは一様、
  未学習のMacro Policyを使わず、古いQを使い回さない。合法性/イベント再確認。
  候補なし・救済探索失敗なら元のtreeに戻る。
- 元の通常探索が完了前に例外で停止した場合は今回の救済の対象外。
  救済はroot限定で子孫・相手の探索は従来通り。未来の救済能力を完全には
  モデル化していない。追加計算予算があるため等計算量比較ではない。
- 既存のSAFETY Goal表現を暫定利用して明示的なキックショットを渡す。
  本来の守備戦術の達成や、Micro SACがキックを学習したことを意味しない。
- 救済ショットのprovenance・root prior sourceは別記録。
  Macro訪問教師、Goal識別、Microの実行行動との対応を整えるまで
  **救済ありの軌跡を既存の統合学習に流し込まない**。
  guardによる最終選択変更と訪問分布教師の不整合にも注意。

## 5. 次にユーザーに提示するコマンド（Phase38 smoke）

まず既存worktreeの有無を確認する。なければ新規作成し、既存artifactsに
シンボリックリンク（既存パスを上書きしない）。既にあるならgit statusを確認し
正しいブランチでpull --ff-onlyのみ。以前のrunを削除しない。

```bash
cd ~/research
git worktree list
git fetch origin phase38-kick-recovery-integration-v1
# 以下2行はworktree未作成の場合のみ
git worktree add -b phase38-kick-recovery-integration-v1 \
  ~/research_phase38 origin/phase38-kick-recovery-integration-v1
ln -s ~/research/artifacts ~/research_phase38/artifacts

cd ~/research_phase38
git status -sb
git rev-parse HEAD
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bill_sub1
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22
python -m pytest -q \
  tests/unit/game/test_nine_ball_kick_recovery.py \
  tests/unit/game/test_nine_ball_mcts_v3.py \
  tests/pipelines/evaluation/test_phase35_root_foul_guard.py
```

テスト成功後、空きGPUをユーザーが確認して番号を直接設定。下記7は例。
read -rpを複数行貼付の途中で使わない（次のコマンドがGPU番号に入る事故あり）。

```bash
cd ~/research_phase38
manifest=artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/run_manifest.json
cprime=artifacts/runs/phase31_value_only_64x2_v1/iteration_001/qv/state_v_v3.pt
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

CUDA確認成功後:

```bash
set -o pipefail
python -u -m scripts.experiments.eval_phase35_root_foul_guard \
  --training-manifest "$manifest" \
  --cprime-value-checkpoint "$cprime" \
  --comparison kick_recovery_only \
  --pairs 1 --start-seed 1760000 \
  --device cuda \
  --output-dir artifacts/runs/phase38_C_kick_recovery_1pair_v1 \
  2>&1 | tee phase38_C_kick_recovery_1pair_v1.log

python -m json.tool artifacts/runs/phase38_C_kick_recovery_1pair_v1/summary.json
```

両者ともC、geometry・root guard ON。キック救済のみOFF/ON。C′引数は共通
評価runnerの仕様で必要だが、この比較のプレイヤーは両方C。
1ペアは動作確認であり勝率の結論ではない。完走・救済試行数・選択数・
実対戦での合法キック再現数（selected_verified_live）・選択後foul・
救済探索失敗・追加試行/探索数を確認。既存出力なら原因確認し別run名を用いる。
設定が完全一致する中断runの再開にはrunnerの--resumeがあるが、
コード変更を混ぜない。

## 6. その後の優先順位（暫定案）

1. Phase38の関連テスト、1ペアの動作確認。問題あれば修正。
2. 別seedの小〜中規模ペア対戦でキック救済の反則率・勝率・入球率・
   fallback率・追加計算量を確認。診断だけに戻り続けない。
3. 残るキック未解決盤面、Position Attack（入球と停止位置制御を分解）、
   BREAKの3ボール要件、必要ならMicroの困難盤面学習・多峰性対策を順に検討。
   最終的な戦術ラベル/学習契約を決める。単なるoracle補助の性能とRLの成果は区別。
4. 改修後の自己対戦データ生成と上位方策・状態価値・Microの統合学習を再開。
   旧モデルを維持し、独立評価、既存研究/上位方策なしの比較、修論の考察へ。
   Phase番号を固定の約束とみなさない（Phase38は現在キック統合に割当済み）。

## 7. 環境・運用

DGX Linux / conda bill_sub1 / Python 3.11 / PyTorch 2.6.0+cu124。
FastFiz build: /tmp/billiards-fastfiz-wpa-phase22。
GPUは共有Tesla V100 32GB級、可視1枚を基本に空き確認。GPU番号7は例で
現在の空きは未確認。CUDA_VISIBLE_DEVICESに誤ってCLI文字列が入り
CUDA unavailableとなったことがある。正しい番号指定で行列積成功、
Phase31配置診断はCPU/GPU集計一致。低いGPU使用メモリだけでは異常と断定しない。
FastFizがCPU実行のため、GPU推論でも物理探索がCPU律速になり得る。

~/researchを主要artifactsの保管元に、フェーズ別git worktreeを使用。
既存.pt/.npz/JSON/log、バックアップ、退避ディレクトリを削除・上書きしない。
GitHubのソースとDGXのローカル成果物は別。ChatGPTはDGXの実行を直接確認できない。
GitHub変更は原則独立branch、変更箇所に対応するテストを指定。全pytestを要求しない。
学習・評価は別run名、SHA256、seed、manifest、設定、終了理由を保存。
時間を大切にし、一つずつ根拠のある改善を行う。

ゼミ資料: 文字少なめ・白黒、差分赤字、コードを載せない。学術用語
「状態価値関数 V(s)」「状態価値ネットワーク（Value Network）」
「行動価値関数 Q(s,a)」「上位方策（Macro Policy）」を用いる。
実験結果と仮説を区別し、対戦数・条件・限界を明記。
節目でRESEARCH_CONTEXTを追記し、引き継ぎの入口を更新する。

この引き継ぎ自体は文書更新のみ。Phase38のコード修正・DGX実行・新学習は行っていない。
