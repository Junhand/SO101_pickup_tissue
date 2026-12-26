# LeKiwi (SO-101) 大豆つかみロボット (ピンセット)

床に大豆を置くと、アーム先端のピンセットで自分で見つけて掴み、背中の箱に入れます。
**学習データもモデルの学習も不要**です。画像の判断は Claude、座標の計算と安全の検査は Python のコードが行います。

<p align="center">
  <a href="media/pickup_tissue.mp4"><img src="media/pickup_tissue.gif" width="360" alt="LeKiwi が床の大豆を掴んで背中の箱に入れる様子 (3 倍速)"></a>
</p>
<p align="center">実機の動作 (3 倍速)。画像をクリックすると等速の動画を開けます。</p>

動画で実行しているコマンドです。

```bash
mise run pick -- --allow-motion --auto --watch --count 10 --fast --speed 1.2
```

> **clone しただけでは動きません。** 落とす動作の録画やカメラの位置合わせは、機体と部屋ごとに違うためです。
> 下の手順 1〜8 を一度だけ行うと、次からは[ふだんの起動](#ふだんの起動)だけで動きます。

## 目次

- [できること](#できること)
- [仕組み](#仕組み)
- [必要なもの](#必要なもの)
- [安全のために (必ず読む)](#安全のために-必ず読む)
- [セットアップ (最初に一度)](#セットアップ-最初に一度)
- [手首カメラだけで掴む](#手首カメラだけで掴む)
- [今後の方針](#今後の方針-大豆の移動を1-粒-5-秒にする)
- [ふだんの起動](#ふだんの起動)
- [オプション](#オプション)
- [困ったとき](#困ったとき)
- [フォルダ構成](#フォルダ構成)

## できること

- **手首カメラ (Gemini 305) だけで**、皿の上の孤立した大豆を 1 粒ずつ掴み、別の皿へ運ぶ ([手首カメラだけで掴む](#手首カメラだけで掴む))
- 床に置いた**大豆 1 粒 (複数粒あれば 1 粒ずつ)**を見つけて掴み、背中の箱に落とす (D435 と Claude を使う従来の方法)
- 置かれるのを待って、**置くたびに自動で**繰り返す
- 掴み損ねたら、画像を見て位置・高さ・手首の向きを**修正して、その場で掴み直す** (1 個につき 3 回まで)
- 下ろす前に位置を直して 1 回で掴めたら記録し、次から**ずれを補正する**

できないこと: 台車の自動移動 (台車は手で動かす)、作業範囲 (腕の前方 約 12〜34cm、左右 約 ±19cm) の外にある物。

## 仕組み

```mermaid
flowchart TD
    A([大豆を置く]) --> B["① 固定カメラ D435 で測る<br/>SAM3.1 が検出し、深度から 3D 位置を計算"]
    B --> C{"② Claude: これは<br/>大豆か?"}
    C -- 違う / 見つからない --> P["Claude が大豆上の 1 点を指し、<br/>深度から測り直す"] --> C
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
| 大豆の検出 | 掴むときは **SAM3.1** (Mac の中で実行。見つからなければ Claude)、位置合わせは **Claude** (見えない場合は SAM3.1) |
| 3D 座標、逆運動学、経路と床の検査、速度、停止 | **Python のコード** |
| モーターの制御 | **Raspberry Pi** の LeRobot (`lekiwi_host`) |

### 失敗したときの位置の修正

位置の修正は、次の 2 つの場面で Claude がカメラ画像を見て行います。

| 場面 | Claude が見る画像 | 直すもの |
| --- | --- | --- |
| **下ろす前** (④) | 手首と固定カメラの現在の画像。前と左へ少し動かした手本、直前の画像 | 前後左右の位置。動かすたびに画像を見直す |
| **掴み損ねた後** (⑥) | 閉じる直前と、持ち上げた後の画像。これまでの失敗の記録 | 掴み直すときの前後左右 (合計 2cm まで)・高さ (−4〜+10mm)・手首の向き (±30 度) |

掴み損ねた後は、**測定し直さず、腕を畳まずに**、次の順で掴み直します。

1. 真上で、Claude が失敗の画像を見て位置の直し方を決め、爪を開いて移動する
2. 掴み損ねで大豆が動いた可能性があるので、「下ろす前」の確認と調整をもう一度行う
3. 下ろして掴む (掴む回数は 1 個につき合計 3 回まで)

位置が合わせられない (見えない、大きく動いた) 場合と、箱に落とした後に床に残っていた場合だけ、測定からやり直します。
下ろす前の調整だけで 1 回目に掴めて、床から消えたことを確認できた位置は記録し、次からの補正に使います。
掴み損ねた後の位置は、大豆が動いた可能性があるので記録しません。
Claude が危険と判断した場合や、接触の疑いがある場合は、掴み直さずに止めます。

LLM が決められる移動量や回数には、コード側で上限があります。LLM が「下ろしてよい」「掴めた」と明言しない限り、先に進みません。

```
┌───────────── Mac (Apple Silicon) ─────────────┐        ┌────────── Raspberry Pi (LeKiwi) ──────────┐
│ pick.py ── SAM3.1 / Claude / 逆運動学          │ ─Wi-Fi→ │ lekiwi_host        腕と台車のモーター      │
│ safety.py  LiDAR の侵入監視 → 緊急停止         │ ←─────  │ sensor_server.py d435   前面 D435 (5600)   │
│ estop.py (緊急停止)                            │         │ sensor_server.py gemini 手首 Gemini360(5601)│
└───────────────────────────────────────────────┘         │ sensor_server.py lidar  上部 LiDAR (5602)  │
                                                           └────────────────────────────────────────────┘
```

| センサー | 取り付け | 使い方 |
| --- | --- | --- |
| RealSense D435 | ロボット前面 | 床の大豆の検出と 3D 位置 (カラー + 深度)。台車に固定なので、位置合わせはロボットを動かさない限り有効 |
| Orbbec Gemini 305 | アーム (手首) | 掴む直前の位置合わせで Claude が見る画像 (カラー) |
| YDLIDAR T-mini Plus | ロボット上部 | 腕の前方に人や物が入ったら緊急停止 (水平 1 面だけを見るので、床の大豆は見えない) |

## 必要なもの

| 種類 | 内容 |
| --- | --- |
| ロボット | [LeKiwi](https://huggingface.co/docs/lerobot/lekiwi) (SO-101 アーム + 台車、Raspberry Pi 5)。アームの先端に**ピンセット**を取り付ける |
| リーダーアーム | SO-101 のリーダー (落とす動作の録画に使う) |
| センサー | Intel RealSense D435 (前面)、Orbbec Gemini 305 (アーム)、YDLIDAR T-mini Plus (上部)。すべて Pi に USB 接続 (D435 は USB 3 を推奨) |
| 箱 | ロボットの背中に固定する小さな箱 |
| LiDAR の電源 | **モバイルバッテリー**(LiDAR 専用。[LiDAR の給電](#lidar-の給電-必ず読む)) |
| 対象 | 大豆 (約 8mm)。床の色と違う、はっきり見える床が望ましい |
| PC | **Apple Silicon の Mac** (SAM3.1 を MLX で動かすため) |
| 契約 | Claude の定額プラン (Pro など。Claude Code が使えるもの) |
| ネットワーク | Mac と Pi が同じ LAN にあること |

## 安全のために (必ず読む)

- **腕が動くプログラムの実行中は、別のターミナルで `mise run estop` を開き、そばで見守ってください。**
  Enter で、腕の力を保ったまま停止します。実行中のターミナルの `Ctrl+C` でも停止します。
- **Pi の `lekiwi_host` を `Ctrl+C` で止めると、腕の力が抜けて落ちます。** 止めるのは腕を畳んだ後にしてください。
- コードが検査するのは**手先の高さと可動範囲だけ**です。車体、カメラ、周りの物との干渉は検査しません。
- 力や負荷は測れないので、**衝突の検知は不十分**です。
- 人や手の接近は、数秒おきの画像でしか確認できません。**動作中は腕に近づかないでください。**
- カメラの画像は、判断のために Claude (Anthropic) へ送られます。人や個人情報が写らない向きに置いてください。

---

## セットアップ (最初に一度)

以下を順番に実行してください。途中で `mise run check` を実行すると、残りの項目が分かります。

### 手順 1. Mac の準備

このプロジェクトは、**ツールの版と実行コマンドを mise**、**Python の環境を pixi** で管理します (conda は使いません)。
詳しくは[mise と pixi の使い方](#mise-と-pixi-の使い方)を見てください。

[Homebrew](https://brew.sh/ja/) を入れてから実行します。

```bash
xcode-select --install                 # git など (入っていれば不要)
brew install mise
echo 'eval "$(mise activate zsh)"' >> ~/.zshrc    # 実行後、ターミナルを開き直す
```

```bash
git clone https://github.com/Junhand/SO101_pickup_tissue.git
cd SO101_pickup_tissue
mise trust && mise install             # pixi を入れる (版は mise.toml で固定)
mise run setup                         # Python 環境を作り、config.json を作る
```

`mise run setup` は次のことをします (数分、約 3GB)。

1. 動作を確認した版の LeRobot (`7957d4e2`)、MLX、SAM3.1 用のライブラリ、このリポジトリを `.pixi/` の環境に入れる (`pixi.toml` と `pixi.lock`)
2. `data/` と、`config.example.json` から `config.json` を作る

> 以後、リポジトリのフォルダで `mise run ...` を実行すれば、環境の有効化は不要です。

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
# 1. このリポジトリを取得して mise を入れる (LeRobot も pixi が同じ版で入れる)
curl https://mise.run | sh
echo 'eval "$(~/.local/bin/mise activate bash)"' >> ~/.bashrc    # 実行後、ログインし直す
git clone https://github.com/Junhand/SO101_pickup_tissue.git
cd SO101_pickup_tissue && mise trust && mise install
mise run pi:setup                       # Python 環境と YDLIDAR SDK (数分〜十数分)

# 2. 以降の lerobot-* コマンドは、このリポジトリのフォルダで pixi の環境を通して実行する
alias lr='pixi run --manifest-path ~/SO101_pickup_tissue/pi/pixi.toml'

# 3. モーター基板のポートを調べる (例: /dev/ttyACM0)
lr lerobot-find-port

# 4. モーターの ID を設定する (新しく組み立てた場合だけ)
lr lerobot-setup-motors --robot.type=lekiwi --robot.port=/dev/ttyACM0 --robot.cameras='{}'

# 5. 腕を校正する (画面の指示に従う。lekiwi_host を止めてから。--robot.cameras='{}' は、カメラを配信サーバーが使っているため)
lr lerobot-calibrate --robot.type=lekiwi --robot.id=my_follower_kiwi --robot.port=/dev/ttyACM0 --robot.cameras='{}'

# 6. Pi の IP アドレスを調べる (Mac の config.json に書く)
hostname -I
```

> `mise run pi:setup` の後は、一度ログインし直してください (シリアルポートと USB カメラの権限: `id` に `dialout` と `video`)。
> Gemini は `pyorbbecsdk` の **v2 系** (`pyorbbecsdk2`) を pixi が入れます。LiDAR は `/dev/ttyUSB0` などに現れます (`ls /dev/ttyUSB*`)。
> Gemini を使うために、**一度だけ** `mise run pi:udev` (sudo) を実行し、Gemini の USB を挿し直します (権限の設定)。
> Mac で更新したら、Pi で `git pull && mise run pi:setup` するだけで同期できます。

**ホストを起動します** (以後、使うたびに実行して、起動したままにします。ターミナル 1)。
手首のカメラ (Gemini 305) は下のセンサー配信で送るので、`lekiwi_host` にはカメラを渡しません。

```bash
cd ~/SO101_pickup_tissue
PORT=/dev/ttyACM0 mise run pi:host
```

このホストは、バッテリー電圧 (サーボの `Present_Voltage`) も、ポート 5603 で配信します。Mac の `state` に表示され、11.0V 以下で警告、10.5V 以下で動作を打ち切ります (`config.json` の `arm.battery_warn_v` / `arm.battery_stop_v`)。

> ⚠️ **ホストを止める (Ctrl+C) と、腕のトルクが切れて、腕が自重で下がります。** 止める前に、`manual` の `rest` で腕を畳んでください。起動し直したホストは、下がった姿勢でトルクを入れ直すので、動かす前に `state` で姿勢を確認し、`ready` で戻します。ホストとセンサー配信は別のターミナルで動かします。Ctrl+C は、止めたい側だけに押してください。

### 手順 4. センサーの配信 (Pi)

D435 (前面)・Gemini 305 (アーム)・LiDAR (上部) は、すべて Pi に USB で接続し、Pi から Mac へ配信します (ターミナル 2、Pi)。

```bash
cd ~/SO101_pickup_tissue
mise run pi:sensors                                # 全部 (LiDAR のポートは by-id で自動選択。変えるなら LIDAR_PORT=...)。一部だけ: SENSORS="d435 lidar" mise run pi:sensors
```

`配信開始: d435 ...` のように表示されれば成功です。センサーが止まったときは自動で作り直します。
配信は認証がなく、同じ LAN の誰でも画像を取得できます。信頼できる LAN だけで使い、必要なら `BIND=<Pi の IP>` で待ち受けを絞ってください。

Mac で受信を確認します (腕は動きません)。`output/sensor_*.png` に画像が保存されます。

```bash
mise run sensors
```

- **D435 は USB 3.0 の青いポートにつなぎ、`lsusb -t` で `5000M` と出ることを確認します。** `480M` (USB 2.0) と出る場合は、ケーブルを奥まで挿し直すか USB 3.0 対応のケーブルにします (今の 640×480・15fps は USB 2.0 でも動きますが、余裕がありません)。
- **D435 を前面に取り付けたら**、腕と、大豆を置く床の両方が見える向きにします。カメラは台車に固定されるので、**取り付け位置を変えたときだけ**手順 7 をやり直します。
- LiDAR の向きを config.json の `lidar.yaw_deg` に設定します (LiDAR の 0 度がロボット正面から反時計回りに何度ずれているか)。
  `check_sensors.py` が「監視範囲の侵入」を表示するので、ロボットの前に手や足を出して反応を確認してください。
  車体や支柱が写る角度は `lidar.ignore_deg` に入れます。

### センサーの電力と USB の規格

給電の計画に使う値です。**公式の値と、フォーラムなどの二次情報の値を分けて書きます。** 二次情報は目安で、実機で測った値ではありません。

| 機器 | 接続 | 電圧 | 電流・電力 | 出典 |
| --- | --- | --- | --- | --- |
| RealSense D435 | USB 3.0 (Type-C) | 5V (USB) | 接続時 約 110mA、動作時 約 440mA (ユーザーの実測)。計画値は 1 台あたり最大 約 2W | 二次情報: [Intel community](https://community.intel.com/t5/Items-with-no-label/D435-Power-Management/m-p/565217)、[RealSense サポート](https://support.realsenseai.com/hc/en-us/community/posts/46791367784979/comments/46793922394003)。公式: [D400 データシート](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf) の "Vision Processor D4 Power Requirements" |
| Orbbec Gemini 305 | USB | 5V DC | **700mA 以上**を要求。平均消費電力 2.0W 未満。ピークの記載なし | 公式: [データシート](https://new-orbbec3d-s3.s3.amazonaws.com/wp-content/uploads/2026/01/06031142/Orbbec_Gemini-305-Datasheet-V1.0_20260105.pdf)、[Orbbec Store](https://store.orbbec.com/products/gemini-305) |
| YDLIDAR T-mini Plus | USB アダプタ基板 (シリアル 230400 baud) | 4.8〜5.2V (推奨 5V) | 推奨電源 **1A**。起動時 標準 840mA / 最大 1000mA、動作時 標準 340mA / 最大 480mA | 電圧と推奨 1A は公式の[データシート](https://cdn.soselectronic.com/productdata/6e/cf/9b94bb2f/t-mini-plus.pdf)。電流の内訳は二次情報 ([RoboShop](https://www.robotshop.com/products/ydlidar-t-mini-plus-2d-compact-lidar-sensor)) |
| Raspberry Pi 5 (USB 側) | USB-A × 4 | 5V | 5V/5A の PD 電源でないと **USB 全体で 600mA**。`usb_max_current_enable=1` で 1.6A | 公式: [USB Power Delivery on Raspberry Pi 5](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009856-WP-1-USB%20Power%20delivery%20on%20Raspberry%20Pi%205.pdf) |

見積もり: Pi の USB から取るのは D435 (約 0.4〜0.5A) + Gemini (0.7A 要求) + モーター基板で、**約 1.1〜1.3A** です。Pi の制限 (600mA) を超え、制限を外した上限 (1.6A) には収まります。
LiDAR を Pi の USB から取ると、起動時の最大 約 1A が加わって上限を超えるので、**LiDAR は別電源 (モバイルバッテリー)** にします。

**この構成では、USB の電流制限を外します (必須)。** 方法は 2 つあります。

1. **`usb_max_current_enable=1` を設定する** (降圧モジュールが 5A 級なら。この環境で採用し、下の実測で確認済み)。
2. **セルフパワーの USB 3.0 ハブ**を経由して D435 と Gemini をつなぐ (降圧モジュールの能力が不明な場合)。

設定は Pi で一度だけ行います (`sudo` と再起動が必要)。

```bash
echo 'usb_max_current_enable=1' | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

再起動後に、**必ず**次を確認します。設定が反映されていて、電圧が下がっていなければ正常です。

```bash
vcgencmd get_config usb_max_current_enable            # usb_max_current_enable=1
vcgencmd pmic_read_adc | grep EXT5V_V                  # 4.9V 以上 (動作中も)
vcgencmd get_throttled                                 # throttled=0x0
```

5V が **4.8V 以下**に下がる、または `get_throttled` が `0x0` 以外になる場合は、降圧モジュールか USB ケーブルが足りません。`config.txt` の行を消して再起動し、ハブにしてください。

**実測結果** (2026-12-25。Raspberry Pi 5 + HW-688 + USB-A → USB-C ケーブル、`usb_max_current_enable=1`、D435 + Gemini 305 + LiDAR を同時に配信):

| 状態 | 過電流 | 配信の再起動 | 5V の最小 |
| --- | --- | --- | --- |
| 設定前 (制限 600mA) | 30 分で 66 回。全ての USB 機器が同時に切断された | 頻発 | — |
| 設定後 (制限 1.6A)、5 分間 | **0 回** | **0 回** | **5.07V** (`get_throttled` は `0x0`、温度 60℃) |

### バッテリーと電源の規格

| 電源 | 規格 | 出典 |
| --- | --- | --- |
| LeKiwi のバッテリー | **12V 4500mAh リチウム**。公称エネルギーは 12V × 4.5Ah = **約 54Wh** (計算値) | [Seeed LeKiwi Full Kit (12V)](https://jp.seeedstudio.com/LeKiwi-Full-Kit-12V-Verision.html) の部品表 |
| 降圧モジュール (12V → 5V) | 基板の印字は **HW-688**。販売店の記載は 入力 DC 9〜36V、出力 5.2V / 5A / 25W (入力 9〜24V なら最大 6A とする店もあり、32〜36V では 3.5A)。出力は USB-A とネジ端子。**製造元のデータシートは未確認**で、同じ名前で定格の違う基板もあるため目安 | 実機の写真と、[Makerlab](https://makerlab-electronics.com/products/24v-12v-to-5v-buck-converter-usb-mobile-phone-dc-dc-step-down-module-lm2596s-hw-688-hcw-p715) などの販売ページ。Seeed のページと[資料](https://files.seeedstudio.com/Bazaar/product_pdf/E2025090401.pdf)には定格なし |
| AC アダプタ | 12V 2A (キット付属) | 同上 |
| サーボ (STS3215) | 定格電流 **900mA** / 個 (12V 系統) | Seeed のデータシート。降圧モジュールの負荷にはならない |
| **LiDAR 用のモバイルバッテリー** | 5V で **1A 以上**を出せること (LiDAR の起動時 最大 約 1A)。**機種・容量は未記入** → 下の欄に書く | LiDAR の規格は前節 |

LiDAR 用のモバイルバッテリーの機種 (自分の環境に合わせて書き換える):

```
機種:                (例: ○○ 10000mAh)
出力:                (例: USB-A 5V 2.4A)
容量:                mAh / Wh
```

注意:

- 降圧モジュール (HW-688) の出力は USB-A で PD ができず、Pi は 5A 電源と認識できません (`max_current` が 900)。そのため `usb_max_current_enable=1` が必要です ([規格の節](#センサーの電力と-usb-の規格))。USB-A → USB-C のケーブルが**細いと 3A を超えて通せない**ので、電圧が 4.9V を下回ったらケーブルを太いものにします。
- モバイルバッテリーは、**電流が小さいと自動で出力を止める**機種があります。LiDAR は動作時 約 0.3〜0.5A ですが、止まる場合は「低電流モード」のある機種か、常時出力のものを使います。
- バッテリーの残量が減ると、LiDAR の回転が不安定になり、チェックサムエラー (`Checksum error`) が増えることがあります。

### LiDAR の給電 (必ず読む)

> Pi 5 の USB は、PD 電源でないと全体で 600mA に制限されるため、[上の設定](#センサーの電力と-usb-の規格)で 1.6A に上げています。
> Gemini は 640×480・15fps に下げ、センサーは 3 秒ずつずらして起動しています (電流の余裕を残すため。制限を上げた後でも、この設定で安定を確認済み)。

**LiDAR (YDLIDAR T-mini Plus) は、Pi の USB ではなく、モバイルバッテリーから給電します。**

- LiDAR は起動時に **最大 約 1A**、動作時に約 0.3〜0.5A を使います (推奨電源は 5V / 1A。電流の内訳はデータシートではなく二次情報)。
- Pi 5 は、5V/5A の PD 電源でないと **USB 全体で 600mA** に制限されます。LeKiwi の降圧モジュール経由の給電では PD ができないので、この制限がかかります。
- D435 と Gemini だけでも、USB の 600mA に近い量を使います。LiDAR を Pi の USB から給電すると、**過電流で全ての USB 機器 (D435・Gemini・LiDAR・モーター基板) が同時に切断されます。**
  切断のたびに配信が止まり、`ttyUSB` の番号が変わり、D435 が `Invalid SKU` という異常な状態になることもあります。

つなぎ方: LiDAR の USB アダプタ基板の、**給電用のポート**にモバイルバッテリーをつなぎます。**データ用のポート**だけを Pi につなぎます。
(アダプタ基板の表記に従ってください。両方を Pi につなぐと、Pi から給電されます。)

**LiDAR がモバイルバッテリーから給電されているかの確認** (Pi に LiDAR のデータ線をつないだ状態で行います):

1. Pi で LiDAR の配信だけを起動します: `SENSORS=lidar mise run pi:sensors`
2. Mac で `mise run sensors` を実行し、`lidar` が ✅ になることを確認します。LiDAR の回転音もします。
3. **モバイルバッテリーのケーブルを抜きます。**
4. 数秒後にもう一度 `mise run sensors` を実行します。
   - **`lidar` が ❌ (応答なし) になり、回転が止まる** → モバイルバッテリー給電です。**正しい状態**です。
   - **回転し続け、✅ のまま** → Pi の USB から給電されています。**誤り**です。配線を直してください。
5. ケーブルを戻して、LiDAR が再び回転し、配信が復帰することを確認します。

過電流の記録は、Pi で次のように調べます。**配信中に 0 回のまま**が正常です。

```bash
journalctl -k --no-pager | grep -c "over-current change"    # 数が増え続けていたら、電力が足りていない
lsusb                                                        # D435 が "Invalid SKU" になっていたら、USB を抜き差しする
```

### 手順 5. 自分の環境の値を設定する (`config.json`)

**5-1. Pi の IP アドレス**: `config.json` の `remote_ip` を、手順 3 で調べた値に書き換えます。

**使う Claude のモデル** (任意): `config.json` の `model` に `"sonnet"` や `"opus"` を書くと、掴む処理と位置合わせの両方で使われます。
空 (`""`) の場合は Claude Code の設定に従います。指定の例は `config.json` のコメントに書いてあります (`//` で始まる行は読み飛ばします。行の途中のコメントは書けません)。
コマンドの `--model` を付けると、その実行だけ優先されます。

**5-2. 静止姿勢**: 腕を折りたたんだ状態で実行します (動きません)。

```bash
mise run manual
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
mise run manual -- --allow-motion
```

```
arm> ready          # 作業開始の姿勢へ
arm> close          # 何も挟まず、最後まで閉じる (指令 0)。表示される measured の値を arm.gripper_empty_closed に書く (ピンセットで約 2.2)
arm> open
```

**5-4. 床の高さ**: **ピンセットの先**を少しずつ下げて、定規で測ります。**床に当たりそうになったら下げないでください。**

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

**5-5. ピンセットと大豆の調整**:

- 手先の位置は URDF の爪の付け根の座標で、ピンセットの長さは別に計算しません。ピンセットが真下を向く (pitch 90 度。85 度だと先端が約 5mm 前へずれる) ので、長さは 5-4 の `floor_z` (ピンセットの先で測った値) に含まれます。
  ピンセットを付け替えたら 5-3 と 5-4 をやり直してください。
- ピンセットは爪より細かく動くので、掴む判定は `arm.grasp_margin` (既定 1.5) と `arm.squeeze` (既定 2.0) を使います。
  `arm> close` の値を見て、大豆を挟んだときと挟まないときの差が小さければ小さくします。強く挟んで大豆が飛ぶ場合は `squeeze` を下げます。
- 高さは `config.json` の `target` の `hover_h_m` (真上)、`mid_h_m` (下ろす直前)、`grasp_h_m` (掴む) を床からの高さで調整します。
  先端が床に当たる場合は `grasp_h_m` を上げ、浮いて掴めない場合は下げます。下限は `arm.z_min` (既定は床の 3mm 上) です。
- 位置合わせ (手順 7) は、対象が大豆だと小さすぎるため、**小さく丸めたティッシュをピンセットで挟んで**実施します (画面の指示のとおり)。
- 大豆が見つからないとき: `output/localize_ir.png` (D435 のカラー画像) を見て、`detect_roi` に入っているか、`target.size_m` の範囲に実寸が入るかを確認します。
  深度が取れない小さな物は、位置合わせ後は「画素の視線と床の交点」で位置を出します (`xyz_source: floor_ray`)。

### 手順 6. 背中の箱へ落とす動作を録画する

箱をロボットの背中に固定します。リーダーアームを Mac に接続して、一度だけ校正します。

```bash
pixi run lerobot-find-port
pixi run lerobot-calibrate --teleop.type=so100_leader --teleop.port=/dev/tty.usbmodemXXXX --teleop.id=my_leader_arm
```

腕を「掴んで持ち上げた姿勢」にします。`move` の 3 番目の値は **`floor_z` + 0.10** です。

```bash
mise run manual -- --allow-motion
```

```
arm> ready
arm> move 0.22 0 0 85
arm> quit            # 「このまま終了しますか」には y
```

録画します。**リーダーアームをロボットと同じ姿勢にしてから** Enter を押してください。
録画中はロボットがリーダーアームと同じに動きます。

```bash
mise run record-drop -- --leader-port /dev/tty.usbmodemXXXX
```

1. 腕を背中の箱の上へ運ぶ (カメラや車体に当てないように、ゆっくり)
2. 爪を開く
3. 静止姿勢に畳む
4. `Ctrl+C` で保存

`config.json` の `arm.drop_start_t` は `0.0` のままにします。再生して確認します。

```bash
mise run manual -- --allow-motion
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
mise run calibrate -- --auto --allow-motion
```

あなたの操作は 1 回だけです。

1. 画面の指示で、**小さく丸めた大豆を爪の間に差し入れて Enter** を押す (指を挟まないように)
2. 手を離して離れる

あとは自動で進み、数分かかります。**合格** (誤差 15mm 以下) すると `data/handeye.json` に保存されます。

| 順 | 内容 | 担当 |
| --- | --- | --- |
| 1 | 周りが安全かを確認して、腕を前に出して爪を開く | Claude が確認、コードが動かす |
| 2 | 大豆が挟まり、手が離れたかを確認する | Claude |
| 3 | 腕を最大 18 の姿勢に動かす | コード |
| 4 | 各姿勢で、爪の大豆を画像から見つける | **Claude** (枠を指定し、コードが深度から 3D 位置を計算)。見えないと答えた姿勢だけ SAM3.1 で検出し直す |
| 5 | 見つけた位置が正しいか、落としていないか、人が近くないかを確認する | Claude |
| 6 | 変換を計算して合否を判定し、爪を開いて腕を畳む (大豆は床に落ちます) | コード |

- Claude の呼び出しは約 40 回です (定額プランの利用枠を使います)。
- Claude が判断できない、または呼び出せない場合は中止します。
- 失敗した場合は `output/handeye_*.png` を確認してください。緑の枠が大豆に合っている必要があります。
- 不合格が続く場合は、検出だけ SAM3.1 にします: `mise run calibrate -- --auto --allow-motion --detector sam`
- 腕が写る範囲が違う場合は、`config.json` の `calibration_roi` (画像上の x1, y1, x2, y2) を調整します。
- Claude を使わず自分の目で確認する場合は、`mise run calibrate` を実行します。
- **D435 の取り付けを動かしたら、この手順と手順 8 をやり直してください。** (D435 は台車に固定なので、台車を動かしただけなら不要)

### 手順 8. 掴み位置を覚えさせる (Claude が実施。3 か所以上)

カメラの測定には数 cm のずれが残ります。最初に数か所で、**Claude がカメラ画像を見ながら位置を合わせて掴み**、
掴めた位置を覚えます。`estop.py` を開き、そばで見守ってください。

```bash
mise run pick -- --allow-motion --learn 3
```

1. 開始の確認に `y`
2. 音声の案内に従って、大豆を床に置いて離れる
3. Claude が真上で画像を見て位置を直し、下ろして掴み、箱に入れる (自動。数分)
4. 次は、**覚えた場所から 5cm 以上離して**置く (中央・左・右など、ばらけさせる)

3 か所覚えると終了します。

- 記録されるのは、**1 回目で掴めて、床から消えたと確認できた場合**だけです。掴み直して成功した場合は、
  大豆が動いた可能性があるので記録しません。別の場所に置いてください。
- この間は、画像を見て直せる量を合計 7cm までに広げています (ふだんは 5cm)。
- 3 回続けて失敗すると終了します。うまくいかない場合は、手動で覚えさせることもできます:
  `mise run manual -- --allow-motion` の `pick` (真上で `w` 前 / `s` 後 / `a` 左 / `d` 右に動かして Enter)。
- 記録の一覧は `manual.py` の `points`、最後の記録の削除は `unteach` です。

大豆が検出されない場合は、`output/localize_ir.png` を見て、置いた場所が `config.json` の
`detect_roi` (画像上の x1, y1, x2, y2) の中に入るように調整してください。

最後に確認します。

```bash
mise run check
```

---

## 手首カメラだけで掴む

腕の先の **Gemini 305** だけで、皿の上の大豆を 1 粒ずつ掴みます (D435 と Claude は使いません。D435 は台車の移動用に空けてあります)。
画像で先端と大豆の位置を合わせ、数 mm ずつ動かして直し、閉じて持ち上げます。

### 前提

- Pi で `mise run pi:host` と `mise run pi:sensors` を、**別のターミナルで**起動します (Ctrl+C は止めたい方だけに)。
- **ホストを止めると腕のトルクが切れて下がります。** 止める前に `manual` の `rest` で畳んでください。起動し直したら、動かす前に `state` で姿勢を確認し、`ready` で戻します。
- バッテリーの電圧は `manual` の `state` に出ます。11.0V 以下で警告、10.5V 以下で動作を止めます (`arm.battery_warn_v` / `arm.battery_stop_v`)。**11.5V を下回ったら充電**してください (2 時間ほど動かすと 11.4V まで下がります)。
- 大豆は**皿の上**に置きます。皿の面の高さは `config.json` の `target.surface_h_m` (既定 0.008) です。
- 腕が届く範囲は、ピッチ 90° (真下) で、土台から約 **28cm まで**です。それより遠い豆は、皿を近づけるか台車を動かします。

### 手順 1. 手首カメラの幾何を校正する (最初に一度。カメラやピンセットを付け替えたら、やり直す)

カメラは、ピンセットの軸に対して約 30° 傾いています。画素から「先端に対する位置」を求める幾何 (傾き・回転・先端の奥行き) を、固定した大豆 1 粒の観測から求めます。

1. 皿の上に、周りから離れた (直径の 2 倍以上) 大豆を 1 粒だけ孤立させます。皿の影が濃い所は避けます。
2. 腕を、その豆の約 7cm 上にします (`manual` の `move X Y 0.03 90`)。`look` で撮り、**豆の画素 (U, V)** を読みます。豆が見えない位置からは始めないでください。
3. 実行します (腕が 12 か所を動きます。床から 3〜6cm の高さを数 cm 動くだけで、掴みません)。

```bash
mise run calibrate-wrist -- --allow-motion --pixel U V
```

- 結果は `data/wrist_geometry.json` に保存されます。**残差が平均で数画素、`zt` (先端の奥行き) が上限の 40cm に張り付いていなければ**良好です (今回: 傾き −30.9°、回転 6.7°、奥行き 20.1cm、残差 平均 2.8 / 最大 9.2 画素)。
- 6cm 横へ動いた位置での予測と実測の差は約 5mm でした。校正だけで 2〜3mm には合わないので、最後の合わせ込みは画像の点と点で行います。

### 手順 2. 1 粒掴む / 連続で運ぶ

| 目的 | コマンド |
| --- | --- |
| 1 粒だけ掴む (腕を、豆の約 7cm 上に置いてから) | `mise run grasp -- --allow-motion` |
| 掴んで、指定位置へ運んで放す | `mise run grasp -- --allow-motion --drop X Y Z` |
| 大豆の高さまで下ろして、閉じずに止める (位置の確認用) | `mise run grasp -- --allow-motion --no-close` |
| 左の皿の孤立した大豆を、右の皿へ、指定回数だけ運ぶ | `mise run pick-beans -- --allow-motion -n 4` |

`pick-beans` は、探す姿勢 (`--search X Y Z`、既定 0.20 0.06 0.05) で、画像の孤立した大豆 (孤立度が直径の 1.8 倍以上) を選び、幾何で真上へ動かして掴みます。
掴めた豆は右の皿 (`--drop X Y Z`、既定 0.203 −0.16 0.02) へ運びます。掴めなかった豆は諦めて次へ進みます。実行前に `estop` を開き、腕の周りを空けてください。

### 掴む手順 ([tissue_pickup/picking/wrist_grasp.py](tissue_pickup/picking/wrist_grasp.py))

1. **幾何で合わせる**: 先端の高さと皿の面の高さから、大豆の中心の水平面を決め、画素から先端に対する (前, 左) を求めて動かします。許容は 3mm。補正の 8 割を当て、1 回に動かす量は遠いとき 8mm、近いとき 3mm までです。
2. **大豆の中心の 1cm 上まで下ろして**、もう一度合わせます (許容 1.5mm)。
3. **大豆の中心の高さまで下ろし、画像の点と点を合わせます。** 爪が合わさる点 (`wrist.grip_px`、既定 (352, 147)) と豆の中心を、画素の差だけで合わせます (先端と豆が同じ奥行きなので、カメラの傾きの計算は要りません)。1 回に 2mm までです。前後のずれは、その高さのまま動かします (爪が豆の両脇を滑ります)。左右のずれが 2mm を超えたら、6mm 持ち上げて直し、また下ろします。
4. 閉じ、4cm 持ち上げて、グリッパーの値で挟んでいるかを確認します。

### 実機で分かったこと

- **下ろす動作で、先端が約 5mm ずれます。** 肘などの遊びのため、同じ位置を指令しても、上から下ろしたあとの実際の位置が約 5mm 違います。そのため、画像での確認を、下ろす前だけでなく、**豆の高さに下ろしたあとにも**行います (手順 3)。
- **閉じる点は、2 本の爪の中点ではありません。** 左の爪はほぼ固定で、右の爪が左へ寄ります。豆は、左の爪の先端に接する位置 (先端 + 豆の半径 約 10px) に置きます。
- **微調整は、数 mm ずつ**にします。1 回に 10mm 動くと、豆を弾いて見失います。
- 開いたときの先端の画素: 左 (342, 147)、右 (374, 147)。爪の間隔は約 13mm、豆は約 8mm なので、左右の許容は片側 2.5mm です。
- グリッパーの値 (ピンセット、指令 0 まで閉じる): 空で約 2.0〜2.3、豆を挟むと 2.6〜3.0。`arm.gripper_empty_closed` と `arm.grasp_margin` (0.2) で判定します。`arm.gripper_closed` と `arm.gripper_min` は 0 です。
- 皿の影の部分では、皿の色が暖色に寄ります。豆の検出は、**色相 12〜42 かつ皿の内側**で行い、彩度には頼りません (露出で変わるため)。
- 先端 (ピンセットの先) は、腕の URDF の先端座標より 5.6cm 下です。`floor_z` は、ピンセットの先が床に着く手先の z です (今回の実測 −0.041)。
- 成功率: 連続の試験で、4 粒中 3 粒 (別の 1 回は、3 粒中 1 粒)。失敗は、掴む前の中止と、点合わせの収束失敗でした。

### 学習用の記録 (`--record`)

`mise run pick-beans -- --allow-motion -n 6 --record` で、1 粒 (1 エピソード) ごとに、学習用のデータを `output/episodes/<名前>/` に残します。成功も失敗も残します。

| ファイル | 中身 | 頻度 (実測) |
|---|---|---|
| `gemini/`, `d435/` | 手首・前面カメラの全フレーム (JPEG) と、`index.csv` (連番と撮影時刻) | 約 30fps |
| `state.jsonl` | 関節の位置、サーボの負荷と電流 | 約 30Hz |
| `actions.jsonl` | Mac が出した関節とグリッパーの指令 | 約 24Hz |
| `events.jsonl` | 区間 (approach, grasp_total, descend, refine, close, lift, carry, release) の開始・終了 | |
| `meta.json` | 成功か、失敗の理由、豆の位置、Pi 側の枚数 | |

- 画像と状態は Pi が保存し、終わると Mac へコピーして、Pi の分を消します (バックグラウンド)。時刻は、Mac と Pi の NTP が合っている前提です。
- **30fps には、Pi のセンサー配信を、カラーのみ・30fps で起動する必要があります**: `SENSOR_FPS=30 GEMINI_DEPTH=0 D435_DEPTH=0 mise run pi:sensors`。環境変数なしの既定は、15fps・深度あり (D435 の深度を使う用途向け) です。
- 大きさは、30 秒のエピソードで約 80MB (2 台のカメラ、JPEG 品質 90) です。1,000 エピソードで約 80GB。
- Pi 側に更新を反映したあと、`pi:host` と `pi:sensors` を起動し直してください (腕を `rest` で畳んでから)。

### リーダーアームで、人のデモを記録する (`teleop-record`)

人が、リーダーアームでロボットの腕を操作して、豆を運ぶ様子を、同じ形式 (`output/episodes/`) で記録します。

```bash
mise run teleop-record -- --leader-port /dev/tty.usbmodemXXXX     # ポートは lerobot-find-port で調べる。1 つだけなら省略できる
```

- 前提: Pi のセンサー配信 (30fps) とホストが起動していること。リーダーアームは、`lerobot-calibrate` で校正済み (`--leader-id`、既定 `my_leader_arm`)。
- 始めるとき、リーダーとロボットの姿勢の差が 15 度を超える関節があれば、リーダーを近づけるよう求められます。
- ターミナルでキーを押して Enter: `s` 開始、`e` 終了 (成功)、`f` 終了 (失敗)、`d` 捨てる、`q` 終了。1 エピソード = 豆を 1 粒、掴んで右の皿へ運ぶまで。
- 安全: 手先が床の下限より下になる指令と、1 コマで 25 度を超える急な飛びは、送りません。緊急停止は `scripts/estop.py`。
- 記録したエピソードは、`scripts/view_episode.py` で確認できます。`meta.json` に `operator: human` が入ります。
- **LeRobot 形式への変換** (ACT などの学習用): `mise run to-lerobot` (人のデモ・成功のみ → `data/lerobot/soybean_human`)。`-- --operator all --include-failures` で全部、`-- --fps 15` で間引き、`-- --since 20261226_085000` で、露出固定後のロボットの記録だけ、などを選べます。`observation.state` と `action` は 6 次元の関節角 (度)、画像は `observation.images.wrist` (手首) と `observation.images.front` (前面) で、30fps の AV1 の動画です。サーボの電流・負荷は `effort.*` (ACT の入力には入りません)。元のエピソード名と、人かロボットか、成否は `meta/source_episodes.json`。
  - Mac で動画を読むときは、`video_backend="pyav"` を指定します (torchcodec は ffmpeg の共有ライブラリがなく、読み込めません)。学習の引数なら `--dataset.video_backend=pyav`。
  - 変換に、`pixi.toml` の `lerobot` に、extras の `dataset` を足しました (`av`, `datasets` など)。
- **学習 (Google Colab)**: [colab/train_act.ipynb](colab/train_act.ipynb) を Colab に開き、上から順にセルを実行します (各セルは、コピーして、貼り付けても動きます)。
  1. Mac で、`mise exec -- pixi run hf auth login` のあと、`mise run push-dataset -- --repo-id ユーザー名/soybean_human` で、データセットを、自分の Hugging Face (既定は非公開) へ送る。
  2. Colab の「シークレット」に、`HF_TOKEN` (読み取り権限) を登録し、ランタイムを GPU にする。
  3. ③のリポジトリ名を書き換え、①〜⑦を実行する。学習のチェックポイントは、Google ドライブ (`マイドライブ/so101/outputs/act_soybean_c50_n10`) に残り、セッションが切れても、⑤を実行し直すと、続きから再開する。
  4. ⑦は、学習に使わなかった最後の 4 件で、予測と、人の動きを比べる (開ループ)。
  - 学習は、ACT (`lerobot-train --policy.type=act`)。入力は、手首・前面カメラと関節の実測、出力は、関節の指令 (チャンク 50 = 約 1.7 秒、0.33 秒ごとに再計画)。`effort.*` は入らない。Mac で小さく試すときは、`pixi.toml` に `accelerate` を足してある。
- **学習したモデルを、実機で動かす** (`run-policy`):
  1. モデルを取る: `mise exec -- pixi run hf download Junhand/act_soybean_c50_n10_mix --local-dir models/act_soybean_c50_n10_mix` (学習が終わった完成版は、リポジトリの直下。途中のチェックポイントは、`checkpoints/030000/pretrained_model/`)。
  2. Pi のセンサー配信を、**学習のデータと同じ条件** (30fps、カラーのみ、露出固定) で起動し、ホストも起動する。腕は、学習のデモの開始姿勢 (畳んだ姿勢 `rest`) にする。
  3. **まず、腕を動かさずに、予測だけを確認**: `mise run run-policy -- --model models/act_soybean_c50_n10_mix --dry-run`。`s` + Enter で始まり、1 回の予測ごとに、観測と推論の時間と、「先頭の指令 − 実測」の差を表示する。差が数度以内なら、妥当。
  4. 実機で動かす (estop を開き、腕の周りを空ける。最初は、必ず、そばで見守る): `mise run run-policy -- --model models/act_soybean_c50_n10_mix --allow-motion --record`。`s` で開始、`e` 成功で終了、`f` 失敗で終了、`q` 止めて終了。`--record` で、試行ごとの記録 (`operator=policy`) が残る。
  - 安全: 手先が床の下限を割る指令は送らない。1 コマの動きは 6 度まで (`--max-step-deg`)。指令と実測の差が 35 度を超えたら止める (`--max-err-deg`)。最長 40 秒 (`--duration`)。緊急停止は `scripts/estop.py`、実行中の Ctrl+C は腕をその場で止める。
  - **開始姿勢**: 学習のデモは、作業姿勢 (左の皿の上、手先 x=0.214 y=0.039 z=0.022、グリッパー約 12) から始まり、畳んだ姿勢 (`rest`) から始まったデモは 0 / 40 件。畳んだ姿勢では、モデルが、大きな指令 (肩 +57 度など) を出してしまう (実測)。そこで、`run-policy` は、既定で (`--start workspace`)、試行の前に、デモの開始姿勢へ動かす。姿勢だけ確認したいときは、`--start-only --allow-motion`。
  - 推論は Mac の MPS で、約 40ms (Colab の CUDA で学習したモデルも、そのまま読める)。0.33 秒ごとに予測し直し、その間は、10 コマ分の指令を、30Hz で送る。
- **全体の可視化**: `mise run plot-episodes` で、`output/episodes_view.html` を作ります (`open output/episodes_view.html`)。人とロボットをラベルで分け、各関節の時系列 (位置・電流・負荷)、腕の図、エピソードの個別選択 (クリックで表示/非表示、Shift+クリックでそのエピソードだけ)、グループごとの平均±標準偏差、時間の正規化を切り替えられます。1 エピソードの画像は、`view_episode.py` で見ます。

### 設定 (`config.json`)

| 項目 | 内容 |
| --- | --- |
| `target.surface_h_m` | 大豆が乗っている面 (皿の底) の、床からの高さ [m] |
| `wrist.grip_px` | 閉じる点の画素 [u, v]。既定 [352, 147] |
| `wrist.aim_front_mm` / `aim_left_mm` | 計算の狙いのずれ [mm]。通常は 0 |
| `arm.battery_warn_v` / `battery_stop_v` | バッテリーの警告 / 停止の電圧。既定 11.0 / 10.5 |
| `arm.x_range` / `y_range` | 手先を動かせる範囲 [m]。腕自身の部品を守るためのものです |
| `arm.gripper_*` | グリッパーの値 (上の「実機で分かったこと」) |

## 今後の方針: 大豆の移動を、1 粒 5 秒にする

**目的**: 皿の山から大豆を 1 粒ずつ掴み、別の皿へ運ぶ動作を、可能な限り速くする。目標は **5 秒/粒**。

**現状**: 手首カメラだけの視覚サーボ (`pick-beans`) で、孤立した豆を 1 粒あたり約 1〜2 分、成功率 約 75% で運べる。山の中の 1 粒は取れない。

### 考え方

- **学習の対象は、「山から 1 粒掴む」(臨界フェーズ) だけ**。接近から持ち上げまでで、目標は約 3 秒。運搬と放しは、録画した動作の再生 (`record_drop`) で約 2 秒にする。
- **データは、スクリプトが自律で集める**。人の仕事は、山の作り直しと、電源・安全の見守りだけ。
- **成功率と速さは、役割を分けて伸ばす**: 成功率は**模倣学習 + DAgger** (スクリプトが手本と介入)、速さは**スクリプトの高速化 + 強化学習**。DAgger は手本の速さが上限になるので、速さは RL で超える。
- **VLM (Claude) は、速さの要る所に使わない**。遅く、ミリ単位の位置も出せないため。目標の選択、成功の確認、失敗時の復帰に限る。
- **強化学習は、模倣学習が基準に届いてから**。いまのスクリプトの成功率と時間を、比較の基準にする。

### 進め方

| 段階 | 内容 | 完了の目安 |
| --- | --- | --- |
| 0. 計測と高速化 | 1 粒の時間の内訳 (整定の待ち、グリッパーの閉じる時間、カメラの遅延、運搬) を測り、スクリプトを速くする。皿と台車の位置を固定する。長時間の運転用に、5A 以上の 12V 電源を用意する。評価の指標: **粒/分、成功率 (1 粒だけ掴めたか)、落とした数** | 基準の指標と、速くしたスクリプト |
| 1. 自律データ収集 | 皿 A → 皿 B → 皿 A と往復して、止まらずに運転し続け、全試行 (失敗も) を記録する。記録: 手首カメラ・前面カメラ (30fps)・関節・指令・成功ラベル (グリッパー値と持ち上げ後の確認で自動判定)・所要時間 | 成功 500 試行以上 |
| 2. ACT (模倣学習) | **成功した試行だけ**で学習する。入力は、手首カメラ + 前面カメラ + 関節。基準のスクリプトと、同じ指標で比べる | 成功率がスクリプトと同等 |
| 3a. 自律 DAgger | ACT を動かし、失敗しそうなとき (挟めていない、止まった、手先が目標から外れた) は、**スクリプトが引き継いで直す**。引き継ぎ以降の軌跡を、「方策の状態に対する手本」として追加し、再学習する。これを繰り返す | 山での成功率の向上 |
| 3b. RL Token (RLT) 型の強化学習 | 下の「強化学習の方針」。速さは、ここで伸ばす | 5 秒/粒 |

**データ収集の 3 つの工夫** (スクリプトは遅く、孤立した豆しか取れないため):

1. **速度のカリキュラム**: 待ち時間と移動速度を、段階的に詰めながら運転し、**成功し、かつ速かった試行だけ**を残す。
2. **山への対応**: 豆の選択の条件 (孤立度) を、段階的にゆるめる。山の縁の豆から始め、二重掴みなどの失敗も、ラベルつきで残す。
3. **多様性**: 皿の位置、照明、豆の量を、少しずつ変える。

### 強化学習の方針

参考: [RL Token: Bootstrapping Online RL with Vision-Language-Action Models](https://arxiv.org/abs/2604.23073) (Physical Intelligence, 2026)。

**論文の方式**: 学習済みの方策 (論文では VLA) の内部表現から、小さな「RL トークン」を取り出す。方策とトークンは**凍結**し、実機では**小さなアクターとクリティック (TD3 系) だけ**を学習する。アクターは、方策が出した行動チャンク (10 ステップ) を入力に取り、それに近づける正則化をかけて、局所的に直す。報酬は疎な 0/1。タスク全体ではなく、5〜20 秒の**臨界フェーズ**だけに適用する。論文では、400〜1000 エピソード (実機データ 15 分〜5 時間) で、臨界フェーズが最大約 3 倍速になり、一部は人のデモより速くなった。論文は、DAgger が人の速度に制限されること、HIL-SERL と PLD が疎な報酬でほとんど学習できなかったことも報告している。

**このプロジェクトでの適用**:

- **基礎方策は、段階 2〜3a の ACT** (論文は VLA)。ACT のエンコーダ出力を圧縮して「トークン」にし、その上にアクター・クリティックを載せる。**これは論文にない適用で、効果は未検証**。うまくいかなければ、基礎方策を小さな VLA (SmolVLA など) に替える。
- **臨界フェーズは「山から 1 粒を掴んで持ち上げるまで」**。それ以外は、方策と再生に任せる。
- **報酬と切り替えは、すべて自動**にする (論文の、人による報酬・切り替えは不要)。
  - 「持ち上げ後も挟んでいる (グリッパー値) かつ 1 粒だけ」で +1、時間の罰を足す。二重掴みは、グリッパー値が 1 粒のときより大きいことで判定する。
  - 臨界フェーズへの切り替えは、手先の高さ (皿の面の上 2cm) で行う。
- **DAgger (スクリプトの介入) を、RL の中でも使う**。論文も、人の介入を学習に含めている。
  - **介入の条件**: RL の方策が、挟めていない、止まった、手先が危険な位置へ向かった、のときは、スクリプトが引き継ぐ。介入前の方策の行動は、報酬 0 で記録する。
  - **介入データの使い方**: 介入後の軌跡を、(1) リプレイバッファに入れる (クリティックの学習)、(2) 基礎の ACT の再学習データに足す (段階 3a と同じ)。アクターの正則化 (参照チャンクへの L2) は、介入後に更新された ACT に対して行う。
  - **役割の分担**: DAgger は成功率を安定させ、RL は速さを伸ばす。介入が多いうちは成功率の改善に効き、少なくなってから、速さの改善に移る。DAgger だけでは、スクリプトの速さが上限になる。
- **リセット**: 皿 A と皿 B の往復で続ける。山が崩れて豆が減ったときだけ、人が山を作り直す (数十粒ごと)。
- **HIL-SERL は、先に行わない**。論文では、疎な報酬でほとんど学習できなかったと報告されている。RLT 型がうまくいかないときの代替とする。
- 安全 (`z_min`、電圧停止、STOP、可動範囲) は、学習中も有効にする。トレーで囲い、豆が飛んで失われるのを防ぐ。

### 代替案: リーダーアームのデモを足す

自律データだけでは、**密な山の中の豆が取れない**こと、**速さの手本がない**ことが弱点になる。段階 2 の成功率が伸びないとき、または 3b で速さが伸びないときは、**リーダーアームの遠隔操作デモを、少量 (50〜100 デモ) 足す**。

- 山から掴む動作を、5〜8 秒で操作する。記録の形式は、自律データと同じにする。
- 自律データと混ぜて、ACT を学習し直す。人のデモは、速さと山の中の豆の手本になる。
- 追加で、**VLM に「取りやすい豆」を選ばせる**案もある (遅いので、接近の前の 1 回だけに使う)。
- 3a と 3b の介入も、スクリプトの代わりに、リーダーアームによる人の介入に切り替えられる (論文と同じ形)。

### リスク

- **5 秒はハードの上限に近い**。サーボの最高速度、グリッパーの開閉時間、カメラの 15fps、ネットワークの往復遅延 (約 0.2 秒) が、先に頭打ちになる可能性がある。段階 0 の計測で確かめる。
- **速さの上限が、スクリプトの速さに引かれる**。速度のカリキュラムと RL で伸ばせなければ、5 秒には届かない。
- **密な山の中の豆**は、スクリプトで取れないため、自律データにも、DAgger の介入にも入らない。ここが弱ければ、上の代替案に切り替える。
- **精度**: 爪の許容は片側 2.5mm に対し、肘の遊びで約 5mm ずれる。ACT が、手首カメラの閉ループで吸収できるかは未検証。
- **DAgger の分布のずれ**: スクリプトの介入が、方策の状態から、うまく手本を出せるとは限らない (スクリプトは、孤立した豆を前提にしている)。介入の成功率を、別に記録する。
- **無人の長時間運転**: 電源 (AC)、サーボの発熱、爪の摩耗、豆の紛失。電圧・温度・連続失敗の回数を監視して、自動で止める。

## ふだんの起動

| ターミナル | 場所 | コマンド |
| --- | --- | --- |
| 1 | Pi | `PORT=/dev/ttyACM0 mise run pi:host` |
| 2 | Pi | `mise run pi:sensors` |
| 3 | Mac | `mise run estop` |
| 4 | Mac | 下のコマンド |

**初回は、区切りごとに確認する形で 1 回試してください。**

```bash
mise run pick -- --allow-motion
```

問題がなければ、動画と同じ自動実行です。

```bash
mise run pick -- --allow-motion --auto --watch --count 10 --fast --speed 1.2
```

1. 開始の確認に `y`
2. 「大豆を床に置いてください」と聞こえたら、置いて離れる
3. 5 秒前の予告の後、腕が動いて箱に入れる
4. 次の大豆を置く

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

## mise と pixi の使い方

| ツール | 役割 | 設定ファイル |
| --- | --- | --- |
| [mise](https://mise.jdx.dev/) | ツールの版 (pixi) を固定し、**実行コマンドの入口**になる (`mise run ...`) | `mise.toml` |
| [pixi](https://pixi.sh/) | Python と依存ライブラリの**環境**を作り、版を `pixi.lock` に固定する | Mac: `pixi.toml` / Pi: `pi/pixi.toml` |

conda や `conda activate` は使いません。環境は `.pixi/` (Pi は `pi/.pixi/`) に作られ、`mise run` が自動で使います。

```bash
mise tasks                                 # 使えるコマンドの一覧
mise run setup                             # Mac: 環境を作る (2 回目以降は差分だけ)
mise run pick -- --allow-motion --auto     # -- の後ろは、そのまま scripts/pick.py に渡る
mise run pi:setup                          # Pi: 環境と YDLIDAR SDK
```

| コマンド | 内容 |
| --- | --- |
| `mise run setup` / `check` / `sensors` | Mac の環境作成 / 初期設定の確認 / Pi のセンサーの受信確認 |
| `mise run pick` / `estop` / `manual` / `calibrate` / `record-drop` | `scripts/` の各コマンド (引数は `--` の後ろ) |
| `mise run grasp` / `pick-beans` / `calibrate-wrist` | 手首カメラだけの掴み / 連続で運ぶ / 幾何の校正 |
| `mise run test` | 実機なしの動作テスト |
| `mise run pi:setup` / `pi:udev` / `pi:host` / `pi:sensors` | Pi の環境作成 / Gemini の権限設定 (一度だけ) / `lekiwi_host` / センサー配信 |

よく使う操作:

- **ライブラリを足す**: `pixi add --pypi <名前>` (Pi は `--manifest-path pi/pixi.toml` を付ける)。`pixi.toml` と `pixi.lock` をコミットします。
- **環境の中でコマンドを実行**: `pixi run python -c "import lerobot"`。対話の環境に入るなら `pixi shell`。
- **LeRobot の版を変える**: `pixi.toml` と `pi/pixi.toml` の `rev` を**同じ値**にします (Mac のクライアントと Pi のホストは同じ版が安全)。
- **環境を作り直す**: `rm -rf .pixi && mise run setup`。
- **mise が「信頼されていない」と言う**: `mise trust` を一度実行します。

## 困ったとき

| 症状 | 確認すること |
| --- | --- |
| `RealSense サーバーから応答がありません` | ターミナル 2 が起動しているか |
| `…の配信から応答がありません` | Pi で `mise run pi:sensors` が起動中か。Pi の IP、ファイアウォール、`sensors.host` |
| センサーの配信が何度も再起動する | センサーを抜き差しする。USB 3 のケーブルか。Pi の電源が足りているか (D435 と Gemini は電力を使う) |
| Pi に SSH できない / 応答しない | Pi の電源 (LeKiwi のバッテリー) が抜けていないか、LED を確認する。IP は DHCP で変わる (`192.168.0.42` → `.43` の例)。`config.json` の `remote_ip` を直し、ルーターの管理画面で `raspi5` の IP を見る。`raspi5.local` が引けない時は IP か `raspi5.lan` を使う |
| USB 機器が同時に切れる / D435 が `Invalid SKU` / `over-current` が増える | 電力不足。[LiDAR の給電](#lidar-の給電-必ず読む)を確認。D435 は USB を抜き差しする |
| `LiDAR: 作業範囲に物があります` で止まる | 前方 `stop_radius_m` 以内に物がないか。車体が写る角度を `ignore_deg` に。確認後 `mise run estop -- --off` |
| `データが古い/時刻がずれています` | Mac と Pi の時計を合わせる (`timedatectl` で NTP を有効に) |
| `関節値が取得できません` / Pi に接続できない | `lekiwi_host` が起動中か、`remote_ip` が正しいか、`ping` が通るか |
| `大豆を特定できません` | `output/localize_ir.png` を見て、`detect_roi` の中に置かれているか |
| `カメラ(三脚)が動いた可能性があります` | D435 の取り付けがずれていないか確認し、手順 7 と 8 をやり直す |
| `範囲 … の外です` / 届かない | ロボットの前方、近すぎない場所に置く |
| `追従ずれが大きいので中止しました` | 何かに当たっていないか。`--speed` を下げる |
| 毎回同じ方向にずれて掴めない | 手順 8 の記録を増やす (`--learn`)。間違った記録は `manual.py` の `unteach` で削除 |
| `claude -p が失敗しました` | `claude` を起動してログインと利用枠を確認する |
| `緊急停止中です (STOP)` | `mise run estop -- --off` |
| `バッテリー電圧が低下しています` / 警告が出る | 充電する。電圧は `manual` の `state` で見る (読めない場合は、Pi のホストを `git pull` して `mise run pi:host` を起動し直す) |
| 手首の掴みで、点合わせが収束しない / 豆を弾く | `output/grasp_*.png` で、豆の検出 (赤い円) と閉じる点 (青い十字) を見る。皿の影が濃いと検出が崩れるので、照明を均す。微調整は 2mm ずつ (`REFINE_STEP_MM`) |
| 手首の掴みで、空振りする | 閉じる点 `wrist.grip_px` を確認する。`--no-close` で豆の高さに下ろして止め、`look` で前面・手首の画像を見る。幾何の校正をやり直す |
| ホストを再起動したら腕が下がっていた | ホストを止めるとトルクが切れる。止める前に `rest`。起動後は `state` で確認し `ready` で戻す |

## フォルダ構成

```
SO101_pickup_tissue/
├── pi/                      Raspberry Pi で動かすもの (git clone して使う)
│   ├── sensor_server.py     D435 / Gemini 305 / LiDAR の配信
│   ├── lekiwi_host.py       lekiwi_host + バッテリー電圧の配信 (ポート 5603)
│   ├── run_sensors.sh       センサー配信を全部起動 (mise run pi:sensors)
│   ├── build_ydlidar.sh     YDLIDAR SDK のビルド
│   └── pixi.toml / pixi.lock  Pi の Python 環境
├── scripts/                 実行するコマンド
│   ├── pick.py              大豆を掴んで箱に入れる (D435 + Claude)
│   ├── grasp.py             手首カメラだけで 1 粒掴む
│   ├── pick_beans.py        孤立した大豆を 1 粒ずつ右の皿へ運ぶ
│   ├── calibrate_wrist.py   手首カメラの幾何の校正
│   ├── check_sensors.py     Pi のセンサー (D435 / Gemini 305 / LiDAR) の受信確認
│   ├── estop.py             緊急停止
│   ├── manual.py            腕の手動操作 (初期設定と確認)
│   ├── record_drop.py       落とす動作の録画
│   ├── calibrate.py         カメラと腕の位置合わせ
│   └── check_setup.py       準備ができているかの確認
├── tissue_pickup/           プログラム本体
│   ├── picking/wrist_grasp.py  手首カメラだけの掴み (まずここを読む)
│   ├── picking/runner.py    D435 + Claude の掴みの手順
│   ├── picking/correction.py  掴めた実績からの位置の補正
│   ├── vision/              カメラ受信、SAM3.1、Claude の点指定、位置合わせ、手首カメラ
│   ├── sensors.py / safety.py  Pi からの受信 / LiDAR の侵入監視
│   ├── battery.py           バッテリー電圧 (Pi のホストから受信)
│   ├── robot/               接続、運動学、安全な移動
│   ├── llm/client.py        Claude の呼び出し
│   ├── calibration.py       位置合わせの手順
│   ├── manual.py            手動操作の中身
│   └── config.py            ファイルの場所と config.json
├── assets/                  ロボットの形状データ (URDF)
├── media/                   デモ動画
├── tests/test_offline.py    実機なしの動作テスト: python tests/test_offline.py
├── config.example.json      設定のひな形
├── mise.toml                ツールの版 (pixi) と実行コマンド
└── pixi.toml / pixi.lock    Mac の Python 環境と、固定した版

実行すると作られる (Git には含めない): config.json, data/, output/, .pixi/
```

## 利用しているものと参考

| 名前 | 使い方 |
| --- | --- |
| [huggingface/lerobot](https://github.com/huggingface/lerobot) (Apache-2.0) | ロボットとの通信と制御。pixi が固定した版を取得 |
| [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0) | アームの URDF ([出典](assets/NOTICE.md)) |
| [SAM3.1 (MLX 版)](https://huggingface.co/mlx-community/sam3.1-bf16) | 大豆の検出。初回に自動で取得。利用条件は配布ページを参照 |
| [NVIDIA GEAR ASPIRE](https://research.nvidia.com/labs/gear/aspire/)、[FaBoAI/Tazuna](https://github.com/FaBoAI/Tazuna)、[google-deepmind/robotics-antigravity-plugin](https://github.com/google-deepmind/robotics-antigravity-plugin) | 設計の参考 (腕を開閉する中間姿勢は antigravity プラグインに由来)。実行には不要 |

ライセンス: [Apache-2.0](LICENSE)
