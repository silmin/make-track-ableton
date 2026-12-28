# make-track-ableton

プロンプトから Ableton Live 12 用の曲をコードで作るプロジェクト。
基準曲（好みの曲）を測って目標にし、素材と合成した波形から Live のプロジェクトと音源を作る。
作業は Claude Code のスキル `make-track` が進める。

![どのフォルダに何を置き、何ができるか](docs/folders.svg)

## はじめに

macOS、Ableton Live 12 Suite、Claude Code が必要（詳しくは「前提」）。
デスクトップ版の Claude を使うなら、[コピーして貼るだけの手順](docs/desktop.md)がある。

```bash
brew install uv ffmpeg rubberband
git clone https://github.com/silmin/make-track-ableton.git
cd make-track-ableton
uv sync
```

## 使い方

1. 参考にしたい曲の音声ファイルを `benchmarks/<ジャンルなどの名前>/` に入れる。
2. 使いたい素材（サンプルパック）があれば、展開して `packs/<パック名>/` に入れる。中のフォルダ構成は自由。
   使えるのは音声ファイル（wav、aif、flac、mp3、ogg）だけ。
3. Claude Code でこのフォルダを開き、作りたい曲と好み（好きな点、避けたい点）を伝える。

   ```
   /make-track <作りたい曲>
   ```

参考曲が無いときや、好みがそのジャンルの `notes.md` にも依頼文にも書かれていないときは、作り始める前に Claude が渡し方を添えて尋ねる。
参考曲が思いつかなければ「候補を探して」と返すと、Claude が 5 曲ほど挙げる。無料配布の曲は Claude が取得し、市販曲は自分でファイルを用意する。
選んだ曲を 1 曲も取得できなかったときは、作り始めずに止まり、どうするかを尋ねる。「任せる」などと伝えてあれば、参考曲なしで進む。
答えた好みは `notes.md` に残る。無ければ「おまかせ」でよい。`notes.md` の見本は `benchmarks/notes.example.md`。
渡し方の詳しい説明と手順は `.claude/skills/make-track/SKILL.md` にある。

聴いた感想を伝えると、曲を直したうえで、当てはまる範囲に応じて次の場所に残す。
ぶつかったときは依頼文を最優先し、次に表の上から順に優先する。

| 当てはまる範囲 | 場所 |
| --- | --- |
| そのジャンルの好み | `benchmarks/<名前>/notes.md` |
| ダンス・電子音楽に共通する好み | `benchmarks/electronic/notes.md` |
| ジャンルを問わない作り方 | `.claude/skills/make-track/lessons.md` |

## フォルダ

| パス | 内容 | 置く人 | git |
| --- | --- | --- | --- |
| `benchmarks/<名前>/` | 基準曲の音声ファイル。`notes.md` は好みのメモ | ユーザー、または依頼を受けて Claude | 手元だけ |
| `benchmarks/electronic/` | ダンス・電子音楽に共通する好みのメモ（`notes.md`）だけを置く。参考曲は置かない | 生成 | 手元だけ |
| `benchmarks/notes.example.md` | `notes.md` の書き方の見本 | 同梱 | 入る |
| `benchmarks/songs.md` | どの曲を何を基準に作ったかの控え | 生成 | 手元だけ |
| `packs/<パック名>/` | 素材 | ユーザー、または依頼を受けて Claude | 手元だけ |
| `packs/SOURCES.md` | 素材の出どころ、利用条件、使うときの注意 | 生成 | 入る |
| `songs/<曲>/song.py` | 曲の内容。コード、メロディ、音作り、アレンジ、ミックスの目標音量 | 生成 | 入る |
| `songs/<曲>/<曲名> Project/` | Live のプロジェクト。Live Set とクリップ用の WAV | 生成 | 手元だけ |
| `songs/<曲>/render/` | 音源。`<曲名>.wav` は Live のマスター出力の録音、`(preview)` は計算で作ったもの | 生成 | 手元だけ |
| `.claude/skills/make-track/` | 曲を作る手順（スキル）と、作り方の決まり | 同梱 | 入る |
| `docs/` | この README の図と、デスクトップ版の手順 | 同梱 | 入る |

「手元だけ」のものは `.gitignore` で除外している。音声は再配布できないものを含み、好みは人ごとに違うため。

基準曲は測るためだけに使い、音声やメロディを曲に取り込まない。

## 曲

リポジトリに入っているのは `song.py` だけで、Live のプロジェクトと音源は `build.py` で作る。
`packs/` の素材を使う曲は、先に `packs/SOURCES.md` を見て素材を集める。基準曲は含まれていない。

| フォルダ | 曲名 | 内容 |
| --- | --- | --- |
| `songs/while-you-sleep` | While You Sleep | プログレッシブハウス、128 BPM、A マイナー、3 分 22 秒 |
| `songs/aozora-dash` | Aozora Dash | ゲーム BGM 風のエレクトロポップ。168 BPM、C メジャー、3 分 20 秒、16 パート。Opus 5.5 が作成 |
| `songs/clear-sky-relay` | Clear Sky Relay | Aozora Dash と同じ依頼で Fable 5.2 が作成。168 BPM、C メジャー（最後のサビで D メジャー）、3 分 20 秒、19 パート |
| `songs/marble-express` | Marble Express | DJ でつなげる構成のかわいいベースミュージック。159 BPM、G マイナー、3 分 31 秒、20 パート。Fable 5.2 が作成 |
| `songs/morning-electronica` | Sunny Side Up | 目覚めに聴く朝の Electronica。鳥の声とカリンバで静かに始まり、4 つ打ちのドロップまで段階的に上がる。120 BPM、C メジャー、3 分 52 秒、22 パート。`packs/` の生楽器のサンプルを使用。鳥の声は CC BY 4.0 の録音（作者 DivyaCM）で、公開するときは作者の表示が必要。Fable 5.2 が作成 |
| `songs/hyperflip-dnb` | Hazard Heart | DJ でつなげる構成の hyperflip。クリップした 4 つ打ちのキックにジャングルのブレイクビーツを重ね、ピアノ、ベル、スタブ、アシッド、ストリングスを重ねる。歌の切り貼りは要所だけで、ビルドの終わりにテープストップを使う。156 BPM、G マイナー、3 分 35 秒、26 パート。マスターはハードクリップ（`CLIP`、-1.4 LUFS）。Fable 5.2 が作成 |
| `songs/pelagic-drift` | Pelagic Drift | DJ でつなげる構成の Liquid Funk（Jungle / DnB / Electronica）。ボーカルチョップなしで、172 BPM のツーステップとジャングル／DnB／グリッチのブレイクビーツに、FM ピアノ・ハープ・ビブラフォン・ボウドビブラフォンのシマーパッド・エモーショナルなリードを重ねる。172 BPM、F マイナー、3 分 26 秒、18 パート。Gemini が作成 |
| `songs/thermocline` | Thermocline | 冒頭 32 小節のベース温存による水中・空の空気感づくりとリム／コンガの有機的グルーヴに、ドロップのハープ・MicroArp・広がりコードの厚みと 16 分刻みのキレのある主旋律を組み合わせた Liquid Funk（ボーカルチョップなし）。170 BPM、E マイナー、3 分 40 秒、17 パート。Gemini が作成 |
| `songs/overclock-sprint` | Overclock Sprint | 硬質でシャープなノンストップ高速 4 つ打ちの J-Core / Hard Trance / Hardcore。174 BPM の締まったハードキックに、16 分で過剰に刻まない王道の裏拍 8 分ハードトランスベース（OffBass）と滑らかにサイドチェインする純サブ（SubDrive）、素直な 909 ハットを組み合わせ、硬質な 16 分シンセシーケンス・ハードリード・スタッカートピアノ・16 分トランスゲート和音・174 BPM グリッチ打楽器を重ねる。174 BPM、F# フリジアンドミナント、3 分 46 秒、16 パート。Gemini が作成 |
| `songs/kinetic-glass` | Kinetic Glass | 澄んだ空気感と 4 つ打ちの踊れる推進力を組み合わせた、疾走め・シーケンス主体の Electronica。冒頭 16 小節はベース温存で立ち上げ、クリーンな生シェイカー／タンバリン／スティック＆グラスタップ（`ShakerPerc`）、4 小節に 1 回（1/4 頻度）のターンアラウンド・アクセントとして鳴る生コンガ＆ジャンベ（`OrgPerc`、140→150 BPM リスライス）、控えめなグリッチトップ、裏拍 8 分ベース＋純サブ（E1〜A1）の上で、マリンバ・コンサートハープ・FM ピアノ・ガラス質プラック・アナログパルスが立体的に絡み合う。特徴的な主旋律（`AccentLead`）は要所の 8 小節のみアクセントとして配置（ボーカルチョップなし）。150 BPM、D メジャー（B マイナー）、3 分 31 秒、18 パート。Gemini が作成 |
| `songs/skill-test-b` | Sugar Wobble | スキルの動作確認で Opus 5.5 が作った 58 秒の試作。Live での録音はしていない |
| `songs/skill-test-c` | Glockenspiel Tram | スキルの動作確認で Opus 5.5 が作った 54 秒の試作。グロッケンのメロディと鳥の声を使う。Live での録音はしていない |
| `songs/skill-test-d` | Signal Flare | スキルの動作確認で Opus 5.5 が作った 68 秒の試作。hyperflip で、マスターはハードクリップ。Live での録音はしていない |

## 道具

```bash
uv run python measure.py benchmarks/<名前>
```

音声ファイルを測る。音量、テンポとキーの推定、帯域のバランス、ステレオの広さ、曲の流れ。
フォルダを渡すと中央値も出す。作った曲も同じコマンドで測れる。
`--timeline` を付けると、8 小節ごとの展開（音量、帯域、打点の数など）も出す。
`--detail` を付けると、間の取り方、メロディの帯域と低音の刻み・音域も出す。
`--pattern` を付けると、帯域ごとの打点の並び（キックやハットが 1 小節のどこで鳴るか）も出す。

```bash
uv run python packs.py <語> <語>
```

`packs/` と Live の Core Library から、パスに語を含む素材を探す。語なしで置き場ごとの件数。
`--pitch` を付けると、実際に鳴る音の高さの推定と、ファイル名の音名との差も出す。

```bash
uv run python build.py songs/<曲>
```

`song.py` の各パートを合成し、Live のプロジェクトとプレビューを作り直す。
Live Set と `<曲名> Project/Samples/Processed/` は毎回作り直すので、Live の上で加えた変更は残らない。
その曲を Live で開いているときは、先に Live を終了させる（未保存の変更があれば中止する）。
トラックごとのピーク、どのトラックがどの帯域と左右の広がりを担っているかの内訳、
ミックスのピークを作っているトラックの内訳、Limiter のゲインの上限（目安）も出す。
マスターをハードクリップする曲（`song.py` の `CLIP`）では、上限の代わりに持ち上げ量ごとの音量を出す。
仕上がりが目安から外れると「注意:」の行を出す。目安の値は `build.py` の冒頭にある。

```bash
uv run python capture.py songs/<曲>
```

Live に曲を実際に再生させてマスター出力を録音し、`render/<曲名>.wav` を作る。
曲の長さぶんの時間がかかり、その間スピーカーから音は出ない。
Live が起動していれば先に終了させ（未保存の変更があれば中止する）、終わったら完成したセットを開く。

## ファイル

| ファイル | 役割 |
| --- | --- |
| `dsp.py` | オシレーター、フィルター、リバーブ、歪み、タイムストレッチなどの部品と、サンプルの読み込み |
| `arrange.py` | 小節と拍の格子、ステムを組み立てる道具、トラックの定義 |
| `build.py` | ステムをクリップに切り分け、Live Set とプレビューを書き出す |
| `liveset.py` | `.als`（gzip された XML）の生成 |
| `capture.py` | Live での再生・録音と、計算結果との照合 |
| `measure.py` | 音声ファイルの測定 |
| `packs.py` | 素材の検索 |

## 仕組み

`build.py` は各パートを曲全体の長さで合成してから、無音で区切り、4 小節または 8 小節ごとに切って
クリップにする。同じ内容のクリップは 1 つの WAV を共有する。サンプルはトラックごとに、
そのトラックの最大ピークが -1 dBFS になる音量で書き出し、トラック間の音量差は Live のフェーダーで付ける。

Live Set はサンプルとテンポだけで成り立つ。トラックにデバイスは無く、リバーブなどの効果は
サンプルに焼き込んである。マスターには Utility（テンプレート由来、ゲイン 0 dB）と、Limiter か Saturator がある。
Saturator は `song.py` が `CLIP` を定義した曲に入り、Digital Clip でマスターをハードクリップする。

クリップはすべてワープあり（Re-Pitch）。セットのテンポが曲のテンポのときに無加工で再生され、
テンポを変えるとピッチごと変わる。

`capture.py` は、マスターの Limiter か Saturator の手前で録った Live の再生音を、`.als` とサンプルから
計算したミックスと照合する（16 kHz 以下で比較）。相関 0.999 未満、またはゲイン差 0.1 dB 超なら失敗として終了する。
Live はテンポを単精度で持つので、端数のあるテンポでは、曲の終わりに向けてサンプル未満のずれが溜まる
（159.05 BPM、3 分半の曲で 0.28 サンプル）。照合では、計算したミックスに同じずれを与えてから比べる。
プレビューの Limiter は自前の近似で、Live の Limiter とは波形が完全には一致しない。
Saturator のハードクリップは Live と同じ計算なので、`capture.py` はその後ろの録音も、
手前の録音に同じクリップをかけたものと照合する。

## 前提

- Mac。Live の起動と終了に macOS の機能を使う。Intel Mac では、`numba` だけ少し古い版が自動で入る。
  Intel 版の動作は Rosetta でビルドと測定まで確かめたもので、実機と `capture.py` での録音は未確認。
- Ableton Live 12 Suite が `/Applications/Ableton Live 12 Suite.app` にあること。
  `.als` の土台に同梱の「8-Track Template」、Limiter の定義に「Quick Start Song」、
  Saturator の定義に Core Library の既定のプリセット、`capture.py` の Max デバイスの定義に Suite のデモ曲を使う。
- `capture.py` には Max for Live が必要。
- Claude Code。スキルはこのフォルダで開いたときに使える。
- `git` と、道具を入れるための [Homebrew](https://brew.sh/ja/)。
- `uv` と `ffmpeg`。`dsp.py` の `stretch()` と `shift()` には `rubberband`（`brew install rubberband`）。

## 注意

`Samples/Processed/` には Core Library や `packs/` のサンプルを加工したものが含まれる。
`packs/` の素材の利用条件は `packs/SOURCES.md` にある。サンプル単体での再配布ができないものと、
作者の表示が必要なものがある。Core Library の規約の扱いは未確認。
作った曲や Live のプロジェクトを公開する場合は、先に条件を確認すること。

## ライセンス

MIT（`LICENSE`）。`packs/` の素材と Live の Core Library には、それぞれの利用条件がある。
