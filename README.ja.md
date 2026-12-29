# TiltCal

[**207区間の比較を開く**](https://sige0002.github.io/tiltcal/compare.html) · [実写の検証画面](https://sige0002.github.io/tiltcal/verify.html) · [ステレオの検証画面](https://sige0002.github.io/tiltcal/pair.html) · [English](README.md)

**手首の動画からカメラの内部パラメータを推定し、AIが指した画像の1画素が作業面でどれだけの距離に相当するかを確認できます。** 既存のCOLMAPやROSの校正値から始めることもできます。基本機能はCPUだけで動き、学習済み重み、カメラ型番、ロボットの関節値は不要です。

```sh
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal solve demo --frames 12 --out example
```

Python 3.10以上で実行し、`example/report.html` を開きます。デモにはカメラが移動する例と固定された例が入っています。固定例はカメラの動きが足りないため推定を見送ります。出力先には実行ごとに空のフォルダを指定します。

[![同じ映像を使ったCOLMAPとの比較](docs/compare-preview.png)](https://sige0002.github.io/tiltcal/compare.html)

## 手元にあるものに合わせて選ぶ

| 手元にあるもの | 操作 | 確認できること |
| --- | --- | --- |
| 動かしたカメラの動画 | `tiltcal solve wrist.mp4 --out lens` | 焦点距離・主点・歪み、推定に使えた範囲、再推定時の変化 |
| 同じ撮影設定の別テイク | `tiltcal solve a.mp4 --repeat b.mp4 --out repeat` | 画面内63点の光線のずれ |
| 卓上の固定カメラ | `tiltcal target board.mp4 --grid 9 6 --out fixed` | [印刷用の盤](https://sige0002.github.io/tiltcal/checker.html)を動かして校正し、未使用の画像でOpenCVとも比較 |
| 既存の校正データ | `tiltcal verify cameras.bin fresh.mp4 --grid 9 6 --out check` | 盤の姿勢推定に使わなかった交点での誤差 |
| 固定されたカメラ2台 | `tiltcal pair left/ right/ --grid 9 6 --out rig` | 各レンズ、左から右への変換、片側から予測した反対側の交点の誤差 |
| 推論器の画像上の予測点 | [前処理を反映](docs/preprocessing.md) | 切り出し・縮小・余白を考慮した元画素、光線、同じ平面上のXY |

### 手首動画を使う

背景に奥行きの違う静止物を入れ、カメラを横に動かしながら向きも変えます。焦点、ズーム、画像の切り出し、電子手ぶれ補正が途中で変わると、1台の固定したレンズモデルで説明できなくなります。固定カメラの前で腕だけが動く場合は盤を使う方法が適します。

```sh
tiltcal solve wrist.mp4 --start 3 --duration 12 --frames 32 --out take
tiltcal solve left.mp4 right.mp4 overview/ --out cameras
tiltcal solve wide.mp4 --geometry fisheye --out wide
```

既定の `adaptive` は画像から歪みの傾向を調べ、通常の放射歪みまたはFOVモデルを選択します。魚眼と分かっている場合は `fisheye` を指定できます。複数ファイルを渡すと各カメラを独立に推定します。相対姿勢の推定には同じ盤の同じ面を同時に見た静止画の組を `pair` に渡します。

`candidate` は内部検査で警告が出なかった候補、`review` は要確認、`insufficient` は推定不能を意味します。候補にも大きな誤差が残る例があります。別の録画と既知寸法で確認してください。

### 既存の校正値と同じ画像で比べる

次の例は内側の交点が横9、縦6、1マスの実測値が20 mmで、許容誤差を2 mmとした場合です。`fresh.mp4` はレンズの推定に使っていない録画を指定します。各レンズについて同じ交点を交互に使い、一方で姿勢を推定して残りで誤差を測ります。

```sh
tiltcal verify lens/cam-01/result.json fresh.mp4 --against cameras.bin \
  --grid 9 6 --square-mm 20 --budget-mm 2 --strict --out paired
```

`paired/report.html` の **Lens disagreement** で、レンズごとに求めた同一画素のXYがどれだけ離れているかを確認できます。姿勢の推定で一部のレンズ誤差を吸収するため、誤差が小さくても奥行き方向の精度は分かりません。モデルを選んだ後にも別の撮影で検証してください。

### 1画素の重みを調べる

[実写の検証画面](https://sige0002.github.io/tiltcal/verify.html)で **Save checks.json** を押し、保存先で次を実行できます。4枚目の画像をOpenPIのPIL前処理で224角にした場合の中央を指定します。

```sh
tiltcal points checks.json --view 4 --letterbox 224 224 --uv 111.5 111.5
```

元画像の (319.5, 239.5) に対応します。2つの校正値で求めたXYの差は0.0061マスです。一方、推論画像で上下左右に1画素移したときの最大変化は0.1581マスです。これはこの撮影での局所的な変化です。盤の外や高さのある物体への適用、向きの変わった別画像への流用には注意してください。

```python
from tiltcal import board_points, reframe

r = board_points("checks.json", [[111.5, 111.5]], view=4, letterbox=(224, 224))
print(r["xy"], r["unit"], r["one_pixel_shift"], r["outside_fit_hull"])

view = reframe("checks.json", letterbox=(224, 224))
print(view.valid_roi)
print(view.rays([[111.5, 111.5]]))
```

座標を整数画素に丸める影響も[自分の撮影で比較](bench/indoor/QUANTIZE.md)できます。TUMの2台で、224角での丸めによる盤上の移動量が、同じ `xyz` 動画から求めたTiltCalとCOLMAPの校正を入れ替えた影響を上回ったのは、1,560点中1,427点と1,536点中1,489点でした。平面に限れば、単純なホモグラフィでも近い精度が得られました。

[実写131枚を用いた検証](bench/preprocessing/REAL.md)では、余白が上下29行と30行になる切り出し条件で、理想的な左右上下対称の計算と比較しました。奥行き500 mm換算の横ずれの中央値はカメラ別に1.34 / 1.23 mmから0.27 / 0.31 mmになりました。正確な手計算と一致しました。この検証には画像変換と交点検出の変化が含まれます。

## COLMAPと比べてどこで有利か

同一の32枚から推定し、公開校正値と比べて光軸方向の奥行き500 mmで画面内63点がすべて10 mm以内だった件数です。推定不能や評価不能も分母に含めます。警告付きの推定値も集計しています。対照のCOLMAP 4.2.1は各行で同じ設定を使い、最後に主点を含めて再最適化しています。

| データ | TiltCalの既定値 | COLMAP | 条件 |
| --- | ---: | ---: | --- |
| ETH3D test | **17/35** | 15/35 | 対応点を追加するピンホール設定。評価可能数は26対28。TiltCalの警告なしは5件で5件とも基準内 |
| MonoVO 偶数番号 | **11/25** | 10/25 | 原寸FOV設定。TiltCalの11件はすべて画角が狭い方のレンズ |
| DROID手首・開発用 | **6/12** | 3/12 | 同系列のカメラからの代表値でも6件 |
| TUM RGB-D・開発用 | 1/6 | **3/6** | OpenCVモデルではCOLMAPが優位 |
| EuRoC・開発用 | **6/6** | 4/6 | 3飛行で2台を繰り返し使用 |

[TUM VIの後半18区間](https://sige0002.github.io/tiltcal/compare.html#TUM-VI-later/fisheye/FISH4_BA)では、魚眼モード指定時の光線の角度誤差中央値は0.089°、事前に選んだCOLMAP魚眼設定は0.138°です。18区間中12区間でTiltCalが小さくなりました。外側の光線は光軸から約88°に達し、全63点で10 mm以内は双方0件、TiltCalは全件要確認です。

[GPUを使った実験](bench/indoor/SEED.md)では、AnyCalibで求めた焦点距離を幾何推定の開始値に追加しました。光線の参照値がある102区間のうち、両方とも93区間で評価に必要な推定値が得られ、同じ41区間が基準を満たしました。既定値はCPUだけで動きます。

同じ機材を複数回使っています。別機種への一般化、実機の位置決め精度、COLMAPへの全面的な優位は未確認です。内部校正から得られるのは光線までです。奥行きとロボット基準への変換には追加の観測が必要です。ステレオでは同じ面を使い、各撮影で盤を静止させ、基線長を実測値と照合してください。[1画素未満の残差でも基線長を誤る実験](bench/target/ROLL.md)があります。

[比較条件・論文・再現手順](bench/indoor/README.md) · [Python・ROS・時刻指定](docs/guide.md) · [COLMAP入力](docs/colmap.md) · [旧版と平面を使う方法](LEGACY.ja.md) · [MIT](LICENSE)
