# TiltCal

[作業動画の57例](https://sige0002.github.io/tiltcal/work.html) · [切り抜き前後の30例](https://sige0002.github.io/tiltcal/crop.html) · [本の表紙の実測](https://sige0002.github.io/tiltcal/) · [English](README.md) · [比較データと再現手順](bench/README.md)

手元に校正板がないとき、**閉じた本や平らなポスターを違う角度から撮影して、カメラの内部パラメータを推定**します。表紙の寸法は不要です。写真、動画、ROSのbagを入力にして、CPU上で処理します。

## 試す

Python 3.10以上の仮想環境で、空の出力先を指定します。OpenCVの版によって特徴点が変わったため、[比較実験](bench/work/README.md)と同じ `opencv-python-headless==4.13.0.92` を指定しています。使用したライブラリの版は `tiltcal work` の結果JSONにも残ります。

```bash
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal demo --out demo
```

`demo/report.html` を開きます。焦点距離685 pxの仮想カメラで12枚の画像を生成し、画像から逆算しています。`Open photo` で `demo/frames/view-02.png` を選ぶと歪み補正の前後を比較できます。写真の処理はブラウザ内で完結します。

## 動画から推定し、使える条件を調べる

`tiltcal work` は、画像中心を主点とする仮定、レンズの歪み、縦横の焦点距離の扱いを変えて複数のモデルを比較します。カメラIDや正解の校正値は推定に使いません。通常の作業動画は実験段階です。校正が目的なら、まず平らな本の表紙をさまざまな向きから撮る方法を推奨します。

```bash
tiltcal work demo --frames 16 --out check
tiltcal work cover.mp4 --geometry plane --repeat take2.mp4 --out lens-check
tiltcal work wrist.mp4 left.mp4 right.mp4 --depth-mm 500 --budget-mm 10 --out rig
tiltcal work wrist.mp4 --compare camera.yaml --start 3 --duration 8 --out compare
tiltcal work ./bag --image-topic /wrist/image_raw --image-topic /side/image_raw --out topics
```

- `scene` が既定です。静止した背景を広く写し、カメラ自体を横に動かしながら上下左右に向きを変えます。固定カメラの前で腕だけ動く場合は情報不足になります。`plane` なら固定カメラに対して平面を傾けて撮影できます。`auto` はカメラの動きが検出された場合に、平面による推定も試します。
- カメラごとに独立に推定します。カメラ間の位置姿勢、同期、ハンドアイ校正は対象外です。複数のROSトピックを指定するには下記の `[bag]` が必要です。
- `rig/report.html` を開くと、画面を12分割した特徴点の分布、撮り足したい方向、推定をやり直したときの変化を確認できます。動画像の先頭からの秒数で指定する区間はファイルのFPSに依存します。DROIDは動画の公称FPSと収録周期が異なります。
- `--repeat` では同じレンズ、解像度、画角で撮った別の動画を比較します。`--compare` では既存のROS校正値と推定後に比較します。いずれも単独で指定します。
- `--depth-mm 500` はカメラの光軸方向の奥行きです。画面の縦横中央80%を9×7点で比較します。表示されるmmはカメラ座標系での投影先の差です。奥行き誤差、外部校正、ロボット自体の位置決め誤差は含みません。
- 各カメラの `result.json` に推定値と判定理由を保存します。無警告の `candidate` だけに仮の `candidate.yaml` を出します。`review` は要確認、`insufficient` は推定不能、`error` は入力などのエラーです。`--strict` で警告や推定不能の終了コードが2になります。

### 実測で分かった限界

[HomoTTの本の表紙](https://sige0002.github.io/tiltcal/crop.html)で、15カメラIDの画像から左20%を取り除きました。同じ特徴点から推定した焦点距離差の中央値は、主点固定で4.46%、自動選択で1.18%、手動で主点を自由にした場合も1.18%でした。自動選択は全15件で主点の推定に切り替わりました。元画像では5%未満が主点固定15件、自動13件で、既知の仮定を使う方がよい場合があります。

[DROIDとTUMの比較](bench/work/README.md)では、評価用の手首カメラ12本のうち一般シーンの既定設定で11本が要確認、1本が推定不能でした。焦点距離差の中央値は推定できた11本で8.25%、COLMAPのピンホール設定で全12本中6.48%です。固定24本はすべて推定を保留しました。

[結果ビューアの先頭の例](https://sige0002.github.io/tiltcal/work.html)では、内部の検査が10 mm以内でも、参照校正値との差は最大11.54 mmでした。安定した推定にも系統誤差が残ります。詳しくは[方式と再現条件](WORK.md)を確認してください。

## 自分のカメラで使う

1. 文字や絵のある硬い表紙を選びます。反射やページのたわみ、同じ模様の繰り返しは避けてください。
2. 解像度、ズーム、ピントを固定し、電子手ぶれ補正を切ります。動かしながら撮る場合は露光を短くします。
3. 正面、左右、上下から平面を見ます。20〜35度ほど傾けた視点を両方向に含め、同じ表紙が見える範囲で画面の四隅にも特徴を入れます。光軸まわりの回転だけでは焦点距離が決まらないことがあります。
4. 同じ設定でもう一度撮り、焦点距離の再現性と画面端の直線を確認します。

```bash
tiltcal book.mp4 --out lens
tiltcal ./photos --frames 16 --out second
```

既定は両端を含む最大12枚の等間隔抽出です。写真はファイル名順に読みます。表示用の回転情報を使わず、保存された画像の座標で結果を返します。

```bash
python -m pip install "tiltcal[bag] @ git+https://github.com/sige0002/tiltcal.git"
tiltcal ./my_bag --image-topic /wrist/image_raw --start 6 --duration 12 --out bag-fit
```

ROS 1・ROS 2のImage、CompressedImageに対応します。この例では最初の画像のヘッダー時刻から6秒後に始まる12秒間を使います。

## 推定値を使う

- `result.json` の `params` は元の画素座標に対する `[fx, fy, cx, cy, k1, k2]` です。既定では主点を画像の中心に、fxとfyを同じ値に固定します。
- `camera.yaml` はROSのplumb_bob形式です。警告があれば `candidate.yaml` に分けます。`--strict` を付けると警告時にYAMLを出さず終了コード2を返します。推定不能時は1です。
- `--crop 320 180 1280 720 --resize 640 360` は左上座標と幅・高さを指定してから縮小したときのYAMLを出します。JSONと画面は元解像度のままです。
- 既に偏った切り抜きが入っている入力では `--free-center`、縦横の倍率が異なる場合は `--free-aspect` を検討してください。歪み補正済みの画像には `--pinhole` を使えます。

## 得意な条件と限界

[HomoTT](https://doi.org/10.5281/zenodo.14638904)の本の接写で開発用2 IDを外した13カメラIDを評価しました。公開された校正板の値に対する焦点距離の絶対相対差の中央値はTiltCalが0.717%、Dingらの実装をRootSIFTと組み合わせた比較が3.882%、GeoCalibの共有simple radial設定が17.599%でした。13件中1件は警告付きで、そのまま集計しています。

同じ本を撮影した条件です。Dingらとの比較は特徴抽出と複数組の集約方法を変更しています。机を撮った別の動画2本では1本が警告付きで6.30%の差、もう1本は重なり不足で推定できませんでした。画素誤差の小ささだけでは正しい校正を判断できません。

さらに同じカメラ群で床・建物・船・紙・アスファルトの[追加62組](bench/TRANSFER.md)を調べました。5%以内は59組、推定不能は1組でした。警告なし42組中41組が5%以内で、警告なしの最大誤差は7.85%でした。被写体を変えた追加評価です。

魚眼、可変焦点、ローリングシャッター時間、実寸の推定には対応していません。高精度な位置決めでは作業範囲の別の対象を使って投影誤差を検証してください。[原理と診断](METHOD.md)も公開しています。
