# TiltCal

[**実データ82入力で試す**](https://sige0002.github.io/tiltcal/bundle.html) · [English](LEGACY.md) · [比較表と再現手順](bench/bundle/README.md) · [推定の仕組みと論文](BUNDLE.md) · [本の表紙の実測](https://sige0002.github.io/tiltcal/)

**ロボットの手首動画から、焦点距離・主点・レンズ歪みを推定します。** 校正板、カメラ型番、ロボットの姿勢、学習済み重みは不要です。CPU上で動きます。

```bash
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal work wrist.mp4 --geometry bundle --check-gray --out lens
```

Python 3.10以上で空の出力先を指定し、`lens/report.html` を開きます。手元に動画がなければ `wrist.mp4` を `demo --frames 12` に置き換えてください。新しい多視点推定は `--geometry bundle` で選びます。既定の `scene` は従来の画像ペアによる推定です。

[![DROIDの手首動画で、推定結果と参照校正値の差を画面上の63点で確認する](docs/bundle-preview.png)](https://sige0002.github.io/tiltcal/bundle.html)

## どこで使うか

* **手首カメラや手持ち動画**では、奥行きの異なる静止物を残してカメラを横に動かし、上下左右にも向きを変えます。注目したい区間は `--start 3 --duration 8` のように秒で指定できます。
* **固定カメラ**で腕だけが動く場合は、本の表紙やポスターをカメラに向けて傾け、`--geometry plane` を使います。寸法を測る必要はありません。
* **既知の校正値**が同じ解像度・切り抜き・フォーカスで使えるなら、それを優先します。`--compare camera.yaml` で推定後に照合できます。`--repeat take2.mp4` は同じ設定で撮り直した別の動画との比較です。
* **複数の動画やROSのbag**は各カメラを独立に処理します。カメラ間の姿勢、時刻同期、ハンドアイ校正は対象外です。[操作ガイド](WORK.md)にPythonとROSの例があります。

```bash
tiltcal work left.mp4 right.mp4 --geometry bundle --depth-mm 500 --budget-mm 10 --strict --out rig
tiltcal work wrist.mp4 --geometry bundle --compare camera.yaml --out comparison
tiltcal work cover.mp4 --geometry plane --repeat second.mp4 --out book-check
```

## 比較結果

同じ32枚を入力し、焦点距離の絶対相対誤差が **5%未満** の本数を全入力で割りました。警告付きの推定も含め、推定不能は未達としています。

| 方法 | DROID 手首 | TUM RGB-D | EuRoC ドローン |
| --- | ---: | ---: | ---: |
| TiltCal bundle | **12/13** | 5/6 | 3/6 |
| 従来の scene | 5/13 | 4/6 | 0/6 |
| COLMAP SIMPLE_PINHOLE | 8/13 | **6/6** | 0/6 |
| COLMAP SIMPLE_RADIAL | 6/13 | 3/6 | 2/6 |
| COLMAP RADIAL ＋ 最終段で主点も調整 | 7/13 | 5/6 | **6/6** |
| カメラ系列から決め打ち | 10/13 | 6/6 | 対象外 |

DROIDの手首13本では、TiltCalは10本が候補、2本が要確認、1本が推定不能です。焦点距離の誤差中央値は値を返した12本で0.60%、COLMAPのピンホール設定は13本で3.29%でした。両方が返した12本では7本でTiltCalの誤差が小さくなりました。[追加の初期値比較](bench/work/COLMAP_MULTISTART.md)でCOLMAPの最良の一律設定は9/13本です。

ただし、DROIDの手首12台のうち開発時に使っていないシリアルは1台です。既知の手首カメラの焦点距離を画像幅に合わせるだけで中央値0.16%でした。TUMとEuRoCの焦点距離はCOLMAPが優勢です。[各入力の結果](bench/bundle/results.csv)と[全条件](bench/bundle/README.md)を公開しています。

## 校正値の使い方と限界

`result.json` に判定理由を保存し、無警告の `candidate` に限り暫定の `candidate.yaml` を出力します。`review` は要確認、`insufficient` は推定不能です。`--strict` は警告か推定不能で終了コード2を返します。

[先頭の手首動画](https://sige0002.github.io/tiltcal/bundle.html#extra-REAL-wrist)では、一部のフレームを外しても焦点距離の変化は0.93%でした。一方、光軸方向に500 mm先の平面で、参照校正値による位置との差は最大26.56 mmでした。`--check-gray` で画素の最下位ビットを落とすと焦点距離が約2倍に変わり、この例ではYAML出力を保留します。内部検査だけで実機の位置決め精度は保証できません。別の対象や信頼できる校正値で照合してください。

以下は本の表紙など平面を撮る場合の手順です。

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
