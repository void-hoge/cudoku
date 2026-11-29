# cudoku

CUDA 上で標準の 9×9 数独をまとめて解くソルバーです。各問題について最初に見つかった解を返します。

## 必要な環境

- CUDA Toolkit（`nvcc`）と対応する NVIDIA GPU・ドライバー
- CMake 3.25 以上、Ninja、C++17 対応コンパイラ

CUDA Toolkit が `/usr/local/cuda` 以外にある場合は、設定時に `-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` を指定してください。

## ビルドと動作確認

GPU を搭載したマシンで、このリポジトリのルートから実行します。

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
```

`release` は最適化ビルド、`default` は Debug ビルドです。プリセットの CUDA アーキテクチャは GeForce RTX 3060 などに対応する `86` です。別の GPU を使う場合は、CMake の設定時に `-DCMAKE_CUDA_ARCHITECTURES=<値>` を指定してください。

## 使い方

```sh
build/release/cudoku puzzles.txt
build/release/cudoku --require-solved --no-output puzzles.txt
```

入力は 1 行 81 文字、空欄は `.` または `0` です。空行と `#` で始まるコメントは読み飛ばし、ファイル名に `-` を指定すると標準入力を読みます。標準出力は入力順に 1 行ずつ、解がなければ `UNSAT` です。`--require-solved` を付けると解のない問題が 1 件でもあれば終了コード 1 になります。`--no-output` は解の出力だけを抑え、検証は行います。カーネル時間とスループットは標準エラーに表示され、転送やホストでの検証は含みません。

## 17 ヒント問題集で検証

[Acceldoku の 17 ヒント問題集](https://github.com/void-hoge/acceldoku/blob/main/sim/data/17puz49158.txt) を使って検証できます。

```sh
mkdir -p build
curl --fail --location https://raw.githubusercontent.com/void-hoge/acceldoku/main/sim/data/17puz49158.txt \
  --output build/17puz49158.txt
cmake --preset release -DCUDOKU_CORPUS="$PWD/build/17puz49158.txt"
cmake --build --preset release
ctest --preset release
```

`CUDOKU_CORPUS` を指定すると、全問題に対し解が得られ、各解が与えられたヒントと行・列・ボックスの制約を満たすことをテストします。

## GPU 連続ベンチマーク

```sh
build/release/cudoku --benchmark-seconds 6 --require-solved --no-output build/17puz49158.txt
```

1 プロセスで入力と作業領域を GPU に置いたまま、ウォームアップ 2 周の後、複数周のカーネルをまとめてキューに積みます。指定秒数は計測ループの実時間の目安で、最後にキューへ積んだ分が終わるまで待ちます。`GPU batch time` は各バッチを囲む CUDA イベント間の時間の合計、`Wall time` はバッチ間の待ち時間も含むループ全体の時間です。どちらにも読み込み・転送・ウォームアップは含めず、解の検証は計測後に出力バッファを初期化して別の 1 周で行います。

### パフォーマンス

GeForce RTX 3060 (Lite Hash Rate), CUDA Toolkit 13.3 で上記の 17 ヒント問題集 49,158 問を使用して計測しました。

| 回 |                  処理数 |             GPU batch time |                  Wall time |
|---:|------------------------:|---------------------------:|---------------------------:|
|  1 | 1,664 周、81,798,912 問 | 6.003 秒、13,627,285 問/秒 | 6.003 秒、13,626,258 問/秒 |
|  2 | 1,669 周、82,044,702 問 | 6.000 秒、13,674,849 問/秒 | 6.000 秒、13,673,835 問/秒 |
|  3 | 1,663 周、81,749,754 問 | 6.000 秒、13,624,271 問/秒 | 6.001 秒、13,623,279 問/秒 |

## 探索方式

- 1 warp を 16 レーンのタイル 2 つに分けます。各タイルは 1 盤面を担当し、9 レーンがボックス、6 レーンが横・縦のバンドを扱います。ボックスとバンドは `__shfl_sync` で候補を交換します。
- 1 ブロック 128 スレッド、最大 4,096 タイルで動作します。各タイルは持ち分を終えると未着手の問題を最大 8 問ずつ追加取得します。小さいバッチでは全タイルに仕事が行き渡るようチャンクを自動で縮め、初期割り当てだけで全問をカバーできる場合は共有カーソルを使いません。
- [tdoku](https://github.com/t-dillon/tdoku/blob/master/src/solver_dpll_triad_simd.cc) の 4×4 triad 表現を採用しています。右端と下端は負の triad（その 3 マスに数字が入らない可能性）です。[fastdoku の NEON 実装](https://github.com/rocketbombs/fastdoku/blob/main/src/tvec_neon.rs) と同じ行境界を保ちつつ、CUDA では 1 行を 32 ビットワード 2 本に分けます。ボックスは `u32x8`（32 バイト）で、独立した候補欄の減算にワード間の借りは不要です。
- 各バンドは、3 ボックスにおける各数字の配置 6 通りを `u32x2` の候補マスクとして保持します。削減が止まったら、全バンドから配置候補が最少の未確定の数字を選びます。候補を均等に二分し、奇数なら小さい側から探索します。
- [Acceldoku](https://github.com/void-hoge/acceldoku) と同様に、各タイルは単一の論理 deque を使います。後で試す側の盤面を前端に積み、後方は未着手の問題への入力カーソルとして保持します。保存時だけ、各ボックスの候補を 9 ビットずつ詰めて 32 バイトから 20 バイトにします。これでボックス 9 個とバンド 6 個を合わせた保存状態は 336 バイトから 228 バイトに減ります。復元後は候補削減から再開し、解を得たら前方の分岐だけを破棄します。
