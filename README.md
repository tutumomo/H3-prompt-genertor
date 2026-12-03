# MiniMax H3 Prompt Generator

本專案為 **MiniMax H3** 專用的本機提示詞生成工具，透過本機 `llama-cpp-python`（支援 CUDA GPU 加速與視覺多模態）解析參考圖片與構想，生成符合 MiniMax H3 格式規範的影片提示詞，並提供簡潔的本機網頁介面（支援繁體中文／英文即時切換）。

---

## 主要功能

- **四種生成模式**：
  - `RF2VA`（參考圖生影片 + 音訊）：支援最多 9 張參考圖片
  - `FL2VA`（純文字生影片）：免圖片直接依文字構想生成
  - `I2VA`（首幀生影片）：依據首幀圖片描述後續動態
  - `FLF2VA`（首尾幀生影片）：依據首幀與尾幀生成過渡運鏡
- **MiniMax 官方運鏡與特效選單**：
  - 內建 MiniMax 官方 15 種 `[command]` 運鏡指令（`[Static shot]`、`[Push in]`、`[Pull out]`、`[Pan left/right]`、`[Truck left/right]`、`[Pedestal up/down]`、`[Tilt up/down]`、`[Zoom in/out]`、`[Tracking shot]`、`[Shake]`）與常用電影感運鏡（Orbit、Low/High angle、Dutch angle、Whip pan、FPV）。
  - 內建 17 種常用畫面特效（鏡頭光學、時間節奏、光影氛圍）。
- **多變體與即時串流輸出**：支援一次生成 1～3 組變體並即時串流顯示、單鍵複製。
- **中／英文介面切換**：右上角一鍵切換繁體中文與英文介面，並透過 `localStorage` 自動記住偏好語言。

---

## 大模型下載來源

請擇一來源下載 **1 個主模型檔（`.gguf`）** 與 **1 個視覺投影檔（`mmproj-*.gguf`）**，並放入專案內的 `models/` 資料夾：

### 來源 1：JonathanColetti（與程式預設檔名一致）
- **下載頁面**：https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/tree/main
- **必下視覺檔**：`mmproj-Qwen3.8-27B-Uncensored-F16.gguf`（0.86 GB）
- **建議主模型**：
  - `Qwen3.8-27B-Uncensored-IQ4_XS.gguf`（14.26 GB，與介面預設路徑相同；另有無 MTP 版 `...-noMTP-IQ4_XS.gguf` 14.05 GB）

### 來源 2：HauhauCS（提供 3-bit 量化，較適合 16GB VRAM）
- **下載頁面**：https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/tree/main
- **必下視覺檔**：`mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf`（0.87 GB）
- **建議主模型（二選一）**：
  - `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q3_K_P.gguf`（12.52 GB，16GB VRAM 推薦）
  - `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_M.gguf`（11.91 GB，顯存餘裕更多）
  - `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf`（14.63 GB，4-bit 畫質較佳，16GB VRAM 會分攤部分至系統 RAM）

> **注意**：`*-FastMTP-*.gguf`、`*-draft-*.gguf`、`*.patch`、`*.sig`、`*.pem`、`SHA256SUMS` 與 `*.json` 等檔案為草稿加速或簽章驗證檔，本專案皆**不需要**下載。

---

## 安裝與啟動（Windows）

### 1. 環境需求
- Windows 10 / 11（x64）
- NVIDIA GPU（建議 12GB～16GB VRAM 以上）與支援 CUDA 13 的 NVIDIA 驅動程式
- Python 3.13（若使用從 GitHub 複製的原始碼，需自行建立環境並安裝相依套件；若使用完整打包版則已內建 `python/`）

### 2. 安裝相依套件（若無內建 `python/` 目錄）
```powershell
python -m venv python
.\python\Scripts\pip install llama-cpp-python packaging diskcache jinja2 numpy Pillow typing-extensions
```
> 若使用 `llama-cpp-python` 的 `+cu130` 版本且系統未安裝 CUDA Toolkit 13，請額外安裝：
> ```powershell
> .\python\Scripts\pip install nvidia-cublas
> ```

### 3. 啟動程式
雙擊執行 `run.bat`，或在終端機執行：
```powershell
.\python\python.exe h3_prompt_generator.py
```
啟動後瀏覽器會自動開啟 `http://127.0.0.1:7860`。

---

## 使用方式

1. **確認模型路徑**：在中間面板確認 `GGUF 模型路徑` 與 `mmproj 路徑` 指向 `models\` 內已下載的檔案。
2. **上傳參考圖片**（依模式需求）：拖曳或點擊左側圖片區上傳圖片（`RF2VA` 最多 9 張、`I2VA` 1 張、`FLF2VA` 2 張）。
3. **設定運鏡與特效**：從左側下拉選單選擇生成數量、鏡頭運動與畫面特效。
4. **填寫構想與分鏡**：選擇提示詞類型，依需要填寫整體構想、分鏡動作（可點擊 `+ 新增分鏡` 插入時間軸標記）與音訊／對白。
5. **生成提示詞**：點擊下方 **生成提示詞** 按鈕，完成後可點擊每個變體右上角的 **複製** 按鈕直接使用。
