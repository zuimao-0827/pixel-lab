# 像素工坊 Pixel Lab（Python 版）

> **執行網址（點開就能用，免安裝）：** （部署到 Streamlit Community Cloud 後填入，形如 https://你的app名.streamlit.app ）

一支以 Python + OpenCV + Streamlit 實作的影像處理小程式：上傳圖片、選擇功能、拉動滑桿，馬上看到處理前後對照，還能把結果下載下來。

## 功能清單

- **二值化（Threshold）**：灰階化後以可調門檻值切成黑白，門檻滑桿 0–255。
- **Canny 邊緣偵測**：高斯平滑去噪後做雙門檻邊緣偵測，低／高門檻皆可調。
- **高斯模糊（Gaussian Blur）**：核心大小 1–51 可調。
- **形態學運算**：侵蝕（Erosion）／膨脹（Dilation）切換，橢圓核心大小可調。
- **亮度／對比**：線性轉換 g = α·f + β，對比 α 與亮度 β 雙滑桿。
- **對比強化**：直方圖等化（EqualizeHist）與 Gamma 校正（γ 可調）切換。
- **HSV 顏色偵測**：轉 HSV 色彩空間後以色相 H 範圍圈出目標顏色。
- **自訂卷積核**：銳化、浮雕、Sobel X/Y、Laplacian、邊緣強化六種 3×3 核切換，套用強度可調。
- **輪廓偵測**：二值化後以 findContours 描出物體外框，門檻值與最小面積可調，並顯示輪廓數量。
- 圖片來源三選一：上傳自己的圖片、內建範例圖、攝影機拍照。
- 處理前／處理後並排對照，結果可下載為 PNG；讀圖失敗等錯誤有提示訊息。

## 操作方式

1. 開啟執行網址（閒置後首次開啟需等服務喚醒，約十幾秒）。
2. 選擇影像來源：範例圖、上傳圖片或攝影機拍照。
3. 在左側欄選擇功能，拉動滑桿即時看效果。
4. 滿意後按「下載處理結果」存成 PNG。

## 使用技術

- Python、OpenCV（opencv-python-headless）、NumPy
- Streamlit（介面與部署：Streamlit Community Cloud）
- 本機執行：`pip install -r requirements.txt` 後 `streamlit run app.py`

## 執行截圖

（部署後補上實際截圖：二值化與 Canny 邊緣偵測各一張。）

## 參考資料

- OpenCV 官方文件：https://docs.opencv.org/
- Streamlit 官方文件：https://docs.streamlit.io/
- 數位影像處理課程教材（對比強化、卷積與 Kernel、顏色空間、邊緣偵測、形態學章節）
