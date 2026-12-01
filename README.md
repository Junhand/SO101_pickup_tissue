# LeKiwi (SO-101) ティッシュ片付けロボット

床にティッシュを置くと、ロボットアームが自分で見つけて掴み、背中の箱に入れます。
**学習データもモデルの学習も不要**です。画像の判断は Claude、座標の計算と安全の検査は Python のコードが行います。

<p align="center">
  <a href="media/pickup_tissue.mp4"><img src="media/pickup_tissue.gif" width="360" alt="LeKiwi が床のティッシュを掴んで背中の箱に入れる様子 (3 倍速)"></a>
</p>
<p align="center">実機の動作 (3 倍速)。画像をクリックすると等速の動画を開けます。</p>

動画で実行しているコマンドです。

```bash
python scripts/pick.py --allow-motion --auto --watch --count 10 --fast --speed 1.2
```

> **clone しただけでは動きません。** 落とす動作の録画やカメラの位置合わせは、機体と部屋ごとに違うためです。
> 下の手順 1〜8 を一度だけ行うと、次からは[ふだんの起動](#ふだんの起動)だけで動きます。

## 目次

- [できること](#できること)
- [仕組み](#仕組み)
- [必要なもの](#必要なもの)
- [安全のために (必ず読む)](#安全のために-必ず読む)
- [セットアップ (最初に一度)](#セットアップ-最初に一度)
- [ふだんの起動](#ふだんの起動)
- [オプション](#オプション)
- [困ったとき](#困ったとき)
- [フォルダ構成](#フォルダ構成)

## できること

- 床に置いた**丸めたティッシュ 1 個**を見つけて掴み、背中の箱に落とす
- 置かれるのを待って、**置くたびに自動で**繰り返す
- 掴み損ねたら、画像を見て位置・高さ・手首の向きを**修正して、その場で掴み直す** (1 個につき 3 回まで)
- 下ろす前に位置を直して 1 回で掴めたら記録し、次から**ずれを補正する**

できないこと: 台車の移動、平たく広がったティッシュ、作業範囲 (腕の前方 約 12〜34cm、左右 約 ±19cm) の外にある物。

## 仕組み

```mermaid
flowchart TD
    A([ティッシュを置く]) --> B["① 固定カメラ D435 で測る<br/>SAM3.1 が検出し、深度から 3D 位置を計算"]
    B --> C{"② Claude: これは<br/>ティッシュか?"}
    C -- 違う / 見つからない --> P["Claude がティッシュ上の 1 点を指し、<br/>深度から測り直す"] --> C
    C -- はい --> D["③ 掴んだ実績で位置を補正し、<br/>真上 (床から 10cm) へ移動"]
    D --> E{"④ Claude: このまま<br/>下ろしてよいか?"}
    E -- ずれている --> F["画像を見ながら前後左右に動かして直す"] --> E
    E -- 危険 --> X([下ろさずに戻る])
    E -- はい --> G["⑤ 下ろして掴み、持ち上げる"]
    G --> H{"⑥ Claude:<br/>掴めたか?"}
    H -- いいえ --> I["Claude が失敗の画像を確認する<br/>(閉じる直前と、持ち上げた後)"]
    I --> M["位置を修正する<br/>前後左右・高さ・手首の向き"]
    M -- "爪を開いて掴み直す (3 回まで)" --> E
    E -- 合わせられない --> B
    H -- はい --> J["⑦ 背中の箱へ落とす (録画した動作を再生)"]
    J --> K{"⑧ 床を測り直す:<br/>無くなったか?"}
    K -- まだある --> B
    K -- はい --> L["下ろす前に直して 1 回で掴めた位置は記録する"] --> A
```

| 役割 | 担当 |
| --- | --- |
| 画像を見て判断する (対象、下ろしてよいか、掴めたか、直し方) | **Claude** (`claude -p`。定額プランの利用枠) |
| ティッシュの検出 | 掴むときは **SAM3.1** (Mac の中で実行。見つからなければ Claude)、位置合わせは **Claude** (見えない場合は SAM3.1) |
| 3D 座標、逆運動学、経路と床の検査、速度、停止 | **Python のコード** |
| モーターの制御 | **Raspberry Pi** の LeRobot (`lekiwi_host`) |

### 失敗したときの位置の修正

位置の修正は、次の 2 つの場面で Claude がカメラ画像を見て行います。

| 場面 | Claude が見る画像 | 直すもの |
| --- | --- | --- |
| **下ろす前** (④) | 手首と固定カメラの現在の画像。前と左へ少し動かした手本、直前の画像 | 前後左右の位置。動かすたびに画像を見直す |
| **掴み損ねた後** (⑥) | 閉じる直前と、持ち上げた後の画像。これまでの失敗の記録 | 掴み直すときの前後左右 (合計 5cm まで)・高さ (−1〜+1.5cm)・手首の向き (±30 度) |

掴み損ねた後は、**測定し直さず、腕を畳まずに**、次の順で掴み直します。

1. 真上で、Claude が失敗の画像を見て位置の直し方を決め、爪を開いて移動する
2. 掴み損ねでティッシュが動いた可能性があるので、「下ろす前」の確認と調整をもう一度行う
3. 下ろして掴む (掴む回数は 1 個につき合計 3 回まで)

位置が合わせられない (見えない、大きく動いた) 場合と、箱に落とした後に床に残っていた場合だけ、測定からやり直します。
下ろす前の調整だけで 1 回目に掴めて、床から消えたことを確認できた位置は記録し、次からの補正に使います。
掴み損ねた後の位置は、ティッシュが動いた可能性があるので記録しません。
Claude が危険と判断した場合や、接触の疑いがある場合は、掴み直さずに止めます。

LLM が決められる移動量や回数には、コード側で上限があります。LLM が「下ろしてよい」「掴めた」と明言しない限り、先に進みません。

```
┌───────────── Mac (Apple Silicon) ─────────────┐        ┌──── Raspberry Pi ────┐
│ camera_server.py ← USB ← RealSense D435 (三脚) │        │ lekiwi_host          │
│ pick.py ── SAM3.1 / Claude / 逆運動学          │ ─Wi-Fi→ │  ├ 腕と台車のモーター │
│ estop.py (緊急停止)                            │ ←─────  │  └ 車載カメラ 2 台    │
└───────────────────────────────────────────────┘        └──────────────────────┘
```

## 必要なもの

| 種類 | 内容 |
| --- | --- |
| ロボット | [LeKiwi](https://huggingface.co/docs/lerobot/lekiwi) (SO-101 アーム + 台車、Raspberry Pi 5、車載カメラ 2 台) |
| リーダーアーム | SO-101 のリーダー (落とす動作の録画に使う) |
| カメラ | Intel RealSense D435 / D435i と三脚 (USB 3 接続を推奨) |
| 箱 | ロボットの背中に固定する小さな箱 |
| PC | **Apple Silicon の Mac** (SAM3.1 を MLX で動かすため) |
| 契約 | Claude の定額プラン (Pro など。Claude Code が使えるもの) |
| ネットワーク | Mac と Pi が同じ LAN にあること |

## 安全のために (必ず読む)

- **腕が動くプログラムの実行中は、別のターミナルで `python scripts/estop.py` を開き、そばで見守ってください。**
  Enter で、腕の力を保ったまま停止します。実行中のターミナルの `Ctrl+C` でも停止します。
- **Pi の `lekiwi_host` を `Ctrl+C` で止めると、腕の力が抜けて落ちます。** 止めるのは腕を畳んだ後にしてください。
- コードが検査するのは**手先の高さと可動範囲だけ**です。車体、カメラ、周りの物との干渉は検査しません。
- 力や負荷は測れないので、**衝突の検知は不十分**です。
- 人や手の接近は、数秒おきの画像でしか確認できません。**動作中は腕に近づかないでください。**
- カメラの画像は、判断のために Claude (Anthropic) へ送られます。人や個人情報が写らない向きに置いてください。

---

## セットアップ (最初に一度)

以下を順番に実行してください。途中で `python scripts/check_setup.py` を実行すると、残りの項目が分かります。

### 手順 1. Mac の準備

[Homebrew](https://brew.sh/ja/) を入れてから実行します。

```bash
xcode-select --install                 # git など (入っていれば不要)
brew install --cask miniforge
conda init zsh                         # 実行後、ターミナルを開き直す
```

```bash
git clone https://github.com/Junhand/SO101_pickup_tissue.git
cd SO101_pickup_tissue
conda create -y -n tissue python=3.12
conda activate tissue
./setup.sh
```

`setup.sh` は次のことをします (数分、約 1.5GB)。

1. 公式の [huggingface/lerobot](https://github.com/huggingface/lerobot) を `third_party/lerobot` に取得し、動作を確認した版 (`7957d4e2`) にする
2. LeRobot の LeKiwi 用の機能、カメラと検出のライブラリを、確認した版で入れる (`constraints.txt`)
3. このリポジトリを入れ、`config.json` を作る

> 以後、**Mac で新しいターミナルを開くたびに**次を実行してください。
>
> ```bash
> cd SO101_pickup_tissue && conda activate tissue
> ```

### 手順 2. Claude Code の準備

```bash
brew install --cask claude-code
claude                                 # 起動して /login (Pro などのアカウント)。ログインできたら /exit
```

以後、`claude` コマンドを打つ必要はありません。プログラムが内部で呼び出します。
環境変数 `ANTHROPIC_API_KEY` があっても使わないので、API の従量課金にはなりません。

### 手順 3. Raspberry Pi の準備

組み立てと Pi の OS の準備は、[公式の LeKiwi ガイド](https://huggingface.co/docs/lerobot/lekiwi)に従ってください。
LeKiwi を LeRobot で動かせている場合は、`6.` に進めます。

```bash
ssh pi@raspberrypi.local               # ユーザー名とホスト名は自分のものに
```

Pi で実行します。

```bash
# 1. Miniforge
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh          # 終わったら一度ログアウトして入り直す

# 2. Mac と同じ版の LeRobot
conda create -y -n lerobot python=3.12
conda activate lerobot
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/huggingface/lerobot.git
cd lerobot && git checkout 7957d4e2dc54e6a5c896986f9c85b0073cbd5fd5
pip install -e ".[lekiwi]"

# 3. モーター基板のポートを調べる (例: /dev/ttyACM0)
lerobot-find-port

# 4. モーターの ID を設定する (新しく組み立てた場合だけ)
lerobot-setup-motors --robot.type=lekiwi --robot.port=/dev/ttyACM0

# 5. 腕を校正する (画面の指示に従う)
lerobot-calibrate --robot.type=lekiwi --robot.id=my_follower_kiwi --robot.port=/dev/ttyACM0

# 6. 車載カメラの番号と、Pi の IP アドレスを調べる
lerobot-find-cameras opencv
hostname -I
```

**ホストを起動します** (以後、使うたびに実行して、起動したままにします)。
`index_or_path` は `6.` で調べた番号に置き換えてください。`front` が前方、`wrist` が手首のカメラです。
映像が上下逆なら `rotation` を `0` にします。

```bash
conda activate lerobot
python -m lerobot.robots.lekiwi.lekiwi_host \
    --robot.id=my_follower_kiwi --robot.port=/dev/ttyACM0 \
    --robot.cameras='{"front": {"type": "opencv", "index_or_path": 0, "fps": 30, "width": 640, "height": 480, "rotation": 180}, "wrist": {"type": "opencv", "index_or_path": 2, "fps": 30, "width": 640, "height": 480, "rotation": 180}}' \
    --host.connection_time_s=86400
```

### 手順 4. カメラ (D435) の設置と配信

上の動画のように、**腕と、ティッシュを置く床の両方が見える位置**に三脚を置き、Mac に接続します。
設置後は、三脚と台車を動かさないでください。

Mac の**別のターミナル**で実行し、起動したままにします。macOS では RealSense に `sudo` が必要です。

```bash
sudo "$(which python)" -I scripts/camera_server.py
```

`配信開始` と表示されれば成功です。この通信は Mac の中だけで使われます。

### 手順 5. 自分の環境の値を設定する (`config.json`)

**5-1. Pi の IP アドレス**: `config.json` の `remote_ip` を、手順 3 で調べた値に書き換えます。

**使う Claude のモデル** (任意): `config.json` の `model` に `"sonnet"` や `"opus"` を書くと、掴む処理と位置合わせの両方で使われます。
空 (`""`) の場合は Claude Code の設定に従います。指定の例は `config.json` のコメントに書いてあります (`//` で始まる行は読み飛ばします。行の途中のコメントは書けません)。
コマンドの `--model` を付けると、その実行だけ優先されます。

**5-2. 静止姿勢**: 腕を折りたたんだ状態で実行します (動きません)。

```bash
python scripts/manual.py
```

```
arm> state
arm> look
```

- `state` の関節の値を `config.json` の `arm.rest` に書きます。
  対応: `pan`=shoulder_pan、`lift`=shoulder_lift、`elbow`=elbow_flex、`wrist`=wrist_flex、`wristR`=wrist_roll
- 目安は pan −9 / lift −102 / elbow 96 度です。**大きく違う場合は動かさず**、手順 3 の校正を見直してください。
- `look` は車載カメラの画像を `output/` に保存します。`front` と `wrist` が合っているか確認します。
- `quit` で終了し、書き換えた値を反映するために起動し直します。

**5-3. 何も挟まず閉じたときの爪の値**: ここから腕が動きます。`estop.py` を開いてください。

```bash
python scripts/manual.py --allow-motion
```

```
arm> ready          # 作業開始の姿勢へ
arm> close          # 表示される measured の値を arm.gripper_empty_closed に書く
arm> open
```

**5-4. 床の高さ**: 爪を少しずつ下げて、定規で測ります。**床に当たりそうになったら下げないでください。**

```
arm> move 0.25 0 0 83
arm> rel 0 0 -0.02      # 目で確認しながら。2〜3 回で床から数 cm になる
```

床から爪の先までの高さ `h` [m] を測り、**`floor_z` = 表示されている手先の z − h** を書きます。
(例: z=−0.06 で高さが 4cm なら `floor_z` は −0.10)

```
arm> rest
arm> quit
```

### 手順 6. 背中の箱へ落とす動作を録画する

箱をロボットの背中に固定します。リーダーアームを Mac に接続して、一度だけ校正します。

```bash
lerobot-find-port
lerobot-calibrate --teleop.type=so100_leader --teleop.port=/dev/tty.usbmodemXXXX --teleop.id=my_leader_arm
```

腕を「掴んで持ち上げた姿勢」にします。`move` の 3 番目の値は **`floor_z` + 0.10** です。

```bash
python scripts/manual.py --allow-motion
```

```
arm> ready
arm> move 0.22 0 0 85
arm> quit            # 「このまま終了しますか」には y
```

録画します。**リーダーアームをロボットと同じ姿勢にしてから** Enter を押してください。
録画中はロボットがリーダーアームと同じに動きます。

```bash
python scripts/record_drop.py --leader-port /dev/tty.usbmodemXXXX
```

1. 腕を背中の箱の上へ運ぶ (カメラや車体に当てないように、ゆっくり)
2. 爪を開く
3. 静止姿勢に畳む
4. `Ctrl+C` で保存

`config.json` の `arm.drop_start_t` は `0.0` のままにします。再生して確認します。

```bash
python scripts/manual.py --allow-motion
```

```
arm> ready
arm> move 0.22 0 0 85
arm> drop            # 録画した動作が再生される
arm> quit
```

### 手順 7. カメラと腕の位置合わせ (Claude が実施)

カメラに写る位置と、腕が動く位置の対応を求めます。**Claude がカメラ画像を見て実施します。**
腕の前方 60cm ほどから物をどかし、腕を静止姿勢にして、`estop.py` を開いてから実行します。

```bash
python scripts/calibrate.py --auto --allow-motion
```

あなたの操作は 1 回だけです。

1. 画面の指示で、**小さく丸めたティッシュを爪の間に差し入れて Enter** を押す (指を挟まないように)
2. 手を離して離れる

あとは自動で進み、数分かかります。**合格** (誤差 15mm 以下) すると `data/handeye.json` に保存されます。

| 順 | 内容 | 担当 |
| --- | --- | --- |
| 1 | 周りが安全かを確認して、腕を前に出して爪を開く | Claude が確認、コードが動かす |
| 2 | ティッシュが挟まり、手が離れたかを確認する | Claude |
| 3 | 腕を最大 18 の姿勢に動かす | コード |
| 4 | 各姿勢で、爪のティッシュを画像から見つける | **Claude** (枠を指定し、コードが深度から 3D 位置を計算)。見えないと答えた姿勢だけ SAM3.1 で検出し直す |
| 5 | 見つけた位置が正しいか、落としていないか、人が近くないかを確認する | Claude |
| 6 | 変換を計算して合否を判定し、爪を開いて腕を畳む (ティッシュは床に落ちます) | コード |

- Claude の呼び出しは約 40 回です (定額プランの利用枠を使います)。
- Claude が判断できない、または呼び出せない場合は中止します。
- 失敗した場合は `output/handeye_*.png` を確認してください。緑の枠がティッシュに合っている必要があります。
- 不合格が続く場合は、検出だけ SAM3.1 にします: `python scripts/calibrate.py --auto --allow-motion --detector sam`
- 腕が写る範囲が違う場合は、`config.json` の `calibration_roi` (画像上の x1, y1, x2, y2) を調整します。
- Claude を使わず自分の目で確認する場合は、`python scripts/calibrate.py` を実行します。
- **三脚か台車を動かしたら、この手順と手順 8 をやり直してください。**

### 手順 8. 掴み位置を覚えさせる (Claude が実施。3 か所以上)

カメラの測定には数 cm のずれが残ります。最初に数か所で、**Claude がカメラ画像を見ながら位置を合わせて掴み**、
掴めた位置を覚えます。`estop.py` を開き、そばで見守ってください。

```bash
python scripts/pick.py --allow-motion --learn 3
```

1. 開始の確認に `y`
2. 音声の案内に従って、ティッシュを床に置いて離れる
3. Claude が真上で画像を見て位置を直し、下ろして掴み、箱に入れる (自動。数分)
4. 次は、**覚えた場所から 5cm 以上離して**置く (中央・左・右など、ばらけさせる)

3 か所覚えると終了します。

- 記録されるのは、**1 回目で掴めて、床から消えたと確認できた場合**だけです。掴み直して成功した場合は、
  ティッシュが動いた可能性があるので記録しません。別の場所に置いてください。
- この間は、画像を見て直せる量を合計 7cm までに広げています (ふだんは 5cm)。
- 3 回続けて失敗すると終了します。うまくいかない場合は、手動で覚えさせることもできます:
  `python scripts/manual.py --allow-motion` の `pick` (真上で `w` 前 / `s` 後 / `a` 左 / `d` 右に動かして Enter)。
- 記録の一覧は `manual.py` の `points`、最後の記録の削除は `unteach` です。

ティッシュが検出されない場合は、`output/localize_ir.png` を見て、置いた場所が `config.json` の
`detect_roi` (画像上の x1, y1, x2, y2) の中に入るように調整してください。

最後に確認します。

```bash
python scripts/check_setup.py
```

---

## ふだんの起動

| ターミナル | 場所 | コマンド |
| --- | --- | --- |
| 1 | Pi | 手順 3 の `lekiwi_host` |
| 2 | Mac | `sudo "$(which python)" -I scripts/camera_server.py` |
| 3 | Mac | `python scripts/estop.py` |
| 4 | Mac | 下のコマンド |

**初回は、区切りごとに確認する形で 1 回試してください。**

```bash
python scripts/pick.py --allow-motion
```

問題がなければ、動画と同じ自動実行です。

```bash
python scripts/pick.py --allow-motion --auto --watch --count 10 --fast --speed 1.2
```

1. 開始の確認に `y`
2. 「ティッシュを床に置いてください」と聞こえたら、置いて離れる
3. 5 秒前の予告の後、腕が動いて箱に入れる
4. 次のティッシュを置く

10 個掴む、2 回続けて失敗する、10 分間置かれない、のいずれかで終了します。
置かれるのを待つ間は、SAM3.1 が見つけられない場合に、床の様子が変わったときだけ (10 秒以上あけて) Claude に位置を聞きます。
「対象=なし」の理由は、待機中の表示の末尾に出ます。

## オプション

`scripts/pick.py` の指定です。

| 指定 | 内容 |
| --- | --- |
| `--allow-motion` | 腕を動かす (必須) |
| `--auto` | 確認は開始時の 1 回だけ。付けないと、腕を動かす前・下ろす前・落とす前に確認する |
| `--watch` | 置かれるのを待って繰り返す (`--auto` と併用) |
| `--learn N` | 掴み位置を N か所覚える (手順 8。`--auto --watch` の動作になる) |
| `--count N` | 掴む個数 |
| `--fast` | 最初の 1 回は、下ろす前の確認を 1 回にする。ずれていれば通常の位置合わせに切り替える。掴み直すときは通常の位置合わせ |
| `--speed 1.0〜1.5` | 腕の速さの倍率。**1.0 から試して**少しずつ上げる |
| `--instruction "…"` | Claude への指示 (例: `"左側を優先して"`) |
| `--model sonnet` | 使う Claude のモデル (省略時は `config.json` の `model`) |
| `--remote-ip` | `config.json` の代わりに Pi の IP を指定 |

Claude の呼び出しは、`--fast` で一度で掴める場合に 3 回です。位置を直すと増えます。画像を見て位置を直す回数は、下ろす途中の高さごとに最大 50 回です (1 回の確認は数秒かかります)。

## 困ったとき

| 症状 | 確認すること |
| --- | --- |
| `RealSense サーバーから応答がありません` | ターミナル 2 が起動しているか |
| カメラの配信が何度も再起動する | D435 を抜き差しする。他のアプリがカメラを使っていないか。USB 3 のケーブルか |
| `関節値が取得できません` / Pi に接続できない | `lekiwi_host` が起動中か、`remote_ip` が正しいか、`ping` が通るか |
| `ティッシュを特定できません` | `output/localize_ir.png` を見て、`detect_roi` の中に置かれているか |
| `カメラ(三脚)が動いた可能性があります` | 手順 7 と 8 をやり直す |
| `範囲 … の外です` / 届かない | ロボットの前方、近すぎない場所に置く |
| `追従ずれが大きいので中止しました` | 何かに当たっていないか。`--speed` を下げる |
| 毎回同じ方向にずれて掴めない | 手順 8 の記録を増やす (`--learn`)。間違った記録は `manual.py` の `unteach` で削除 |
| `claude -p が失敗しました` | `claude` を起動してログインと利用枠を確認する |
| `緊急停止中です (STOP)` | `python scripts/estop.py --off` |

## フォルダ構成

```
SO101_pickup_tissue/
├── scripts/                 実行するコマンド
│   ├── pick.py              ティッシュを掴んで箱に入れる
│   ├── camera_server.py     D435 の画像を配信する (sudo)
│   ├── estop.py             緊急停止
│   ├── manual.py            腕の手動操作 (初期設定と確認)
│   ├── record_drop.py       落とす動作の録画
│   ├── calibrate.py         カメラと腕の位置合わせ
│   └── check_setup.py       準備ができているかの確認
├── tissue_pickup/           プログラム本体
│   ├── picking/runner.py    掴む手順の全体 (まずここを読む)
│   ├── picking/correction.py  掴めた実績からの位置の補正
│   ├── vision/              カメラ受信、SAM3.1、Claude の点指定、位置合わせ
│   ├── robot/               接続、運動学、安全な移動
│   ├── llm/client.py        Claude の呼び出し
│   ├── calibration.py       位置合わせの手順
│   ├── manual.py            手動操作の中身
│   └── config.py            ファイルの場所と config.json
├── assets/                  ロボットの形状データ (URDF)
├── media/                   デモ動画
├── tests/test_offline.py    実機なしの動作テスト: python tests/test_offline.py
├── config.example.json      設定のひな形
├── setup.sh                 Mac の準備
└── requirements.txt / constraints.txt   ライブラリと版

実行すると作られる (Git には含めない): config.json, data/, output/, third_party/
```

## 利用しているものと参考

| 名前 | 使い方 |
| --- | --- |
| [huggingface/lerobot](https://github.com/huggingface/lerobot) (Apache-2.0) | ロボットとの通信と制御。`setup.sh` が取得 |
| [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0) | アームの URDF ([出典](assets/NOTICE.md)) |
| [SAM3.1 (MLX 版)](https://huggingface.co/mlx-community/sam3.1-bf16) | ティッシュの検出。初回に自動で取得。利用条件は配布ページを参照 |
| [NVIDIA GEAR ASPIRE](https://research.nvidia.com/labs/gear/aspire/)、[FaBoAI/Tazuna](https://github.com/FaBoAI/Tazuna)、[google-deepmind/robotics-antigravity-plugin](https://github.com/google-deepmind/robotics-antigravity-plugin) | 設計の参考 (腕を開閉する中間姿勢は antigravity プラグインに由来)。実行には不要 |

ライセンス: [Apache-2.0](LICENSE)
