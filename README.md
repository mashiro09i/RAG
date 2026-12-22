# 實驗室生物安全／設施設計 RAG

本專案已由單一 FAISS 檢索範例升級為**按文件結構解析、優先級分區、雙語混合檢索、1-hop 文件關聯、重排、信心閘門與引用排序**的 Parent–Child RAG。PDF 原文保存在 `rawdata/`；解析後以 SQLite 管結構，以每個優先級分區一組 FAISS + BM25 管搜尋。

## 文件盤點與個別解析策略

設定在 `config.yaml` 的 `document_profiles`；未知 PDF 才使用一般英文手冊設定。

| 文件 | 已檢視的結構 | Profile 與切分方式 |
|---|---|---|
| `實驗室生物安全規範_110.06.04` | 80 頁、無書籤；名詞／中英詞表在前段；第 3–5 章是含 ■、W、L、L/A、P■ 等符號的等級矩陣；附錄 1 將條文註釋集中在書末 | `tw_core` / `legal_matrix`。以版面座標及字詞座標抽每個條號、完整要求、等級符號；附錄按條號保留完整註釋。建立名詞及符號詞典。第 24 頁是矩陣用法示例，不當成正式要求矩陣重複入庫。 |
| `實驗室生物安全指引_110.12.21` | 195 頁、無書籤；繁中敘述型章節，含多層編號 | `tw_core` / `narrative`。章節標題內跨頁組段，再做 Parent–Child；不跨章混切。與 CBH 同號章節只標成待核對的對照候選。 |
| `canadian-biosafety-standard-third-edition.pdf` | 168 頁、有書籤；規範含 Matrix 3.2、5.1 等多頁表格，表頭有 CL2–CL4，列下另有說明 | `en_standard` / `legal_matrix`。用 PyMuPDF 表格格線抽列、表頭與適用等級，保留 Matrix 共用導讀；條號列與可辨識的列下說明綁在一起。跨文件同號只作候選對照。 |
| `cbh-gcb-eng.pdf` | 366 頁、無書籤；多層章節編號與長篇說明 | `en_handbook` / `narrative`。由章名與編號標題建立章節邊界，跨頁段落可切，但不跨節混合；與 CBS 同號章節建立候選對照。 |
| `DRM2.108022024.pdf` | 1,237 頁；有大量書籤；Chapter、Section、深層編號與長篇設計要求 | `en_standard` / `design_manual`。以書籤階層作章節麵包屑，在同一節內切 Parent–Child；與 Desk Guide 同號只作候選對照。 |
| `DRMDeskGuide1.0.pdf` | 58 頁；以導讀、段落及項目符號為主；自動表格偵測容易把多欄導讀誤認成表格 | `en_handbook` / `design_guide`。不套用矩陣表格切分；保留章／節與條列脈絡，再切段落。 |

## 儲存階層

| 層 | SQLite 結構 | 內容 |
|---|---|---|
| L0 文件 | `documents` | 文件角色、語言、分區、優先級、解析 Profile |
| L1 章節 | `sections` | 章節麵包屑、Matrix 共用導讀、頁碼範圍 |
| L2 單元 | `units` | 完整 matrix row、條文註釋、敘述父段、名詞定義、圖片說明 |
| L3 搜尋塊 | `children` | 短向量／BM25 搜尋文字、LLM 脈絡句及 JSON metadata；命中後回填 Parent 原文 |
| 關聯 | `unit_relations` | 附錄註釋、原文引用及跨文件同號候選對照，含關係類型、信心與證據說明 |

矩陣搜尋塊的 JSON 欄位包含 `summary`、`key_terms`、`doc_role`、`chunk_kind`、`ref_targets`，另保留 `clause_id`、`applicable_levels`、原始符號與其圖例說明。規則能確定的欄位由程式抽取；每個 L3 chunk 再以低成本模型產生短脈絡與 JSON。若 API 失敗，該塊仍有規則型摘要／JSON，並快取結果供增量更新重用。

## 檢索流程

```text
問題
  → 規則式路由：本地規範／技術設計／跨文件比較；抽等級、條號、矩陣意圖
  → 中英擴展 + 詞典／圖例注入
  → tw_core、en_standard、en_handbook 各自做向量 + BM25，再以 RRF 合併
  → 分區配額與每來源上限，避免最大手冊淹沒台灣核心文件
  → Voyage Rerank
  → 1-hop 條文註釋／引用／候選對照擴展
  → L1 章節導讀與 L2 完整原文回填
  → 檢索信心閘門；不足時拒答
  → 回答逐句要求標註 [S#]，只列出回答實際引用的來源並依 rerank 相關度排序
```

路由與配額在 `config.yaml` 的 `partition_candidate_quotas`。預設中文／在地問題優先保留 `tw_core` 名額；比較問題保留三區候選；設施設計問題增加 DRM 與手冊候選。查詢包含 BSL/CL 等級時會提高等級 metadata 相符的候選；條號、矩陣、長篇解釋會影響結構偏好。來源最多保留 `max_per_source` 個父塊。

關聯邊包含：同一份台灣規範中條號相同的「條文 ↔ 附錄註釋」；原文出現明確引用時建立引用邊；跨文件相同條號只叫做 `same_identifier_crosswalk_candidate`，不宣稱法律上的承襲或等效，且最多擴展一跳。跨文件對照的候選關係仍需人工確認。

## 表格、矩陣與圖片

`table_image_parser.py` 專責版面單元：

- CBS 以表格列、等級欄與填色方塊抽取 Matrix row；Matrix 導讀保存在 L1；能確認相鄰列下說明時併入該條，不會把一段說明當成下一條要求。
- 台灣《規範》的寬欄／無框矩陣改用座標字詞解析，避免 PyMuPDF 併錯欄；例如 3.2.1 會保留完整要求及 `BSL-2: W`，再用符號圖例解釋 W。
- 定義表與符號圖例另建詞典，供 BM25、metadata 與查詢擴展使用。
- 內嵌圖片排除重複小圖／頁眉後建立 image unit，擷取鄰近圖說；啟用時以 GPT-6.1 Terra 視覺輸入產生 caption、OCR、summary、key terms、linked section 與裝飾圖旗標。圖像描述屬輔助索引，回答仍需引用文件文字／圖說。PDF 中純向量繪製、未嵌入的圖形不一定會被當作 image unit 偵測。

## 檢索信心、拒答與引用

信心是**檢索證據強度的啟發式分數，不是答案正確機率**。目前綜合 rerank 相關度、問題詞在候選原文中的覆蓋率、向量與 BM25 共識、來源多樣性；另檢查明確條號有沒有命中、指定 BSL/CL 是否出現在適用 metadata。低於 `confidence_threshold`、rerank 低於 `rerank_score_threshold`、缺 rerank 分數、條號缺漏或等級不符都拒答。指標會寫到應用程式日誌。

每個法規事實句要求回答模型附 `[S1]` 等證據標記；程式只輸出被引用的來源，並依 rerank 分數由高至低最多列出 `max_source_references` 筆。引用標記仍由模型產生，並非逐句法律正確性證明。不同文件適用範圍或等級不一致時，提示模型分別說明，不得合併成同一規定。

答案快取包含完全相同問題及高門檻向量相似快取；相似快取要求意圖、等級、條號與結構路由完全一致，門檻預設 0.985，索引版本改變或快取逾 14 天即不使用。索引重建時保留 chunk metadata 快取以減少重複 LLM 費用。

## 模型與成本設定

- 回答：`openai:gpt-6.1-terra`。
- 查詢改寫與每 chunk metadata：較低成本 `openai:gpt-6-luna`。
- 圖片摘要：`openai:gpt-6.1-terra` 視覺輸入；預設關閉，需明確啟用。
- Embedding：`voyage-4-lite`，1024 維；OpenAI credit 耗盡後切換。Voyage 說明目前該系列前 200M embedding tokens 有免費額度。[Voyage 價格](https://docs.voyageai.com/docs/pricing)
- Reranker：`rerank-2-lite`，需 `VOYAGE_API_KEY`。

此專案要避免共用 key 被索引工作意外耗盡，採用以下預設：

- 回答使用 GPT-6.1 Terra；官方標準 API 單價為每百萬輸入／輸出 token $1／$5。chunk metadata 使用 GPT-6 Luna，為 $0.10／$0.50，約為 Terra 單價的十分之一。[官方模型價格](https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true&site_locale=en)
- 查詢擴展預設關閉，避免每個問題多打一個 LLM 請求；中英詞典及雙語 BM25 仍會使用。跨語查詢命中率不足時再開啟。
- metadata 仍可逐 chunk 以 Luna 增強，使用 12 chunks/request、併發 2、每批最多輸出 1,200 tokens，且每次 ingest 的預估 metadata 費用上限為 $3。達上限後改用規則型 metadata，不中止解析或索引。
- 已成功的 metadata 會按 chunk 內容與模型快取；失敗或預算不足的 fallback 會標記為未增強，下次可重試，不會被當成成功結果永久快取。
- 內嵌圖片仍會做版面偵測和鄰近圖說索引，但 Terra 視覺解讀預設關閉；需要讀圖中文字時再用 `--enable-vision`，可用 `--skip-vision` 明確關閉。
- 查詢回答最多輸出 1,200 tokens；語意快取減少完全相同或幾乎相同問題的重複回答成本。

費用上限是本程式依字元數估算的 metadata 上限，不是供應商帳戶硬性上限，也不包含 embedding、回答、rerank、圖片解讀或同 key 的其他使用者。共用 key 應另在 API 專案層設定支出通知／使用上限，並避免把 key 放入程式碼或日誌。

## 建置與執行

請先確認 `.env` 有 `VOYAGE_API_KEY`（embedding、rerank）及可用的生成模型 key（目前 OpenAI 設定使用 `OPENAI_API_KEY`；若改用 Claude，需 `ANTHROPIC_API_KEY` 並調整模型設定）。Voyage key 無效或受限速時 rerank 可能失敗，信心閘門會保守拒答。切勿將 `.env` 貼到對話、程式碼或提交 Git；一旦 key 出現在聊天或程式碼中，立即撤銷並重發。

```powershell
.venv\Scripts\python.exe ingest.py --rebuild --skip-llm-metadata --skip-vision
# 已有 SQLite chunks，只續建/恢復向量索引，不重新解析 PDF 或重切 chunks
.venv\Scripts\python.exe ingest.py --resume-index
# 查看建置狀態（不呼叫 API）
.venv\Scripts\python.exe ingest.py --status
# 無 embedding 額度或 Voyage API TPM 太低時，可建本機 BM25 備援索引
.venv\Scripts\python.exe ingest.py --rebuild --bm25-only --skip-llm-metadata --skip-vision
# 需要視覺讀圖時才開啟，會額外使用 GPT-6.1 Terra API
.venv\Scripts\python.exe ingest.py --rebuild --enable-vision
.venv\Scripts\python.exe ask.py "台灣規範 3.2.1 適用哪些工作區？"
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

新索引寫入 `index/partitions/tw_core`、`en_standard`、`en_handbook`。增量更新只重解析變動文件，再重建受影響的分區；更新後會重建該分區的 FAISS 與 BM25。FAISS 每完成一個 embedding 批次（預設 8 個 child）便保存分區 checkpoint；`--resume-index` 只讀取現有 SQLite chunks 續建缺少或未完成的分區，不重新解析 PDF 或重切 chunks。最後成功後自動發佈正式索引並清除 checkpoint。正在送出的批次若程序在 API 回覆或 checkpoint 落盤前中斷，該批仍可能重送。執行 `ingest.py --status` 可查看各分區 child 數、正式 FAISS 狀態與已保存進度，不呼叫 API。`--rebuild` 會重新解析文件；既有 chunks 只需續建向量索引時請用 `--resume-index`。

LINE webhook 先快速確認收到訊息，再於背景執行 RAG 並推播答案；內部例外只記錄在伺服器日誌，不會把堆疊或金鑰錯誤送給使用者。

目前此工作目錄六份 PDF 已完成解析切塊，SQLite 有 17,909 個 child chunks；三個分區的本機 BM25 索引已建成。FAISS 向量索引尚未建成：OpenAI embedding 回報 `credit_balance_exhausted`；Voyage key 可認證，但未設定付款方式時限制為 3 RPM／10K TPM，完整向量建置批次被限流。Voyage rerank 在評測時也遇到限流。向量額度恢復後執行標準 `--rebuild` 指令；目前可用 `HybridRetriever` 做 BM25-only 檢索，但信心閘門會在 rerank 缺分數時拒答，不能視為完整混合 RAG。

## 架構取捨與改進優先級

| 細節 | 好處 | 代價／限制 | 判斷 |
|---|---|---|---|
| 依文件型態客製 parser；法條／矩陣保留完整單元 | 條件、例外、等級與表頭不易拆散；台灣重要小文件不會被長英文手冊淹沒 | PDF 版面變更時要維護規則；掃描版或字型異常仍可能漏抽 | 必要，並以每份 PDF 的整合測試守住已知版型 |
| L0–L3 SQLite 階層與 Parent–Child | 小塊召回、完整原文回答；方便查頁碼、章節與附錄註釋 | Parent 太長會增加上下文 token；向量與 SQLite ID 必須同步維護 | 合適；目前依章節／完整條文回填並限制 top-k |
| 三個文件分區＋向量/BM25＋RRF | 台灣資料有保留名額；法條號靠 BM25、語意問題靠向量；RRF 避免不同分區的原始距離硬比 | 多分區索引和配額增加建置與調參工作；路由分類錯誤會改變候選比例 | 合適，先以評測題庫校準配額，不急著換資料庫 |
| 一跳 SQLite 關聯與同號候選對照 | 可補台灣條文附註、明文引用及可能相關外文段落 | 同條號不等於法律來源或規範等效；錯誤邊可能把無關內容帶進來 | 保留一跳；跨文件關係需人工確認，禁止標成既定承襲 |
| Rerank、信心閘門、句級引用與排序參考資料 | 降低不相關資料被回答採用的風險，找不到依據時可拒答，參考來源按相關度列前 | rerank 需要外部服務；信心是啟發式，會有誤拒或誤放；引用標籤仍由生成模型產生 | 法規問答必要防線；評測後才能宣稱門檻足夠，仍需人工覆核高風險答案 |
| Metadata、答案快取、非同步 LINE 回覆 | 脈絡摘要提升召回，快取減少重複 API，非同步避免 webhook 超時 | 首次索引仍有 API 花費；語意快取若條件太寬會回錯舊答案 | 保留高相似門檻、路由一致檢查、內容版本失效與估算預算上限 |

### 必要修正與本次納入

1. **共用 key 花費控制：**回答輸出上限、查詢擴展預設關閉、metadata 使用 Luna 並設每次 ingest 預估上限、視覺解讀預設關閉、批次與併發受限；失敗的 metadata fallback 可下次重試。這些只約束本專案，不能限制共用 key 的其他程式。
2. **逐文件測試：**測試六個 Profile 的分區／文件型態，並分別驗證台灣規範的矩陣與詞表、台灣指引的章節敘述、CBS 長矩陣條文、CBH 深層章節、DRM 書籤章節、Desk Guide 不誤判為矩陣；另測路由與來源排序。
3. **可信度驗證：**準備每份文件各自的題目，再加入台灣條文＋附註、台外比較、同號異義、例外條件與等級查詢。至少記錄 Hit@k、MRR、來源命中、拒答正確率、錯誤回答率；25–30 題只適合作為初始集，門檻不能只靠它一次定案。
4. **索引可追溯：**資料更新後重建受影響分區，引用留存文件版本、頁碼、條號；跨文件對照維持候選標記。API 連線失敗時不能把部分 SQLite 解析結果當成可用索引。

### 可考慮但現在不急著加

- **Query classifier／metadata prefilter：**目前路由、等級與結構偏好是規則抽取，對簡單問題省錢且可預測。若題庫顯示路由錯誤，再用小模型只處理模糊查詢，或加上 metadata 硬過濾；避免把「BSL-3」這種查詢條件當成硬排除規則而漏掉同義等級。
- **視覺版面 fallback：**目前內嵌圖像可選用 VLM；掃描頁、向量繪製方塊或合併儲存格若在測試集持續漏抽，再針對失敗頁渲染裁切圖，而不是整本 PDF 全頁送模型。
- **LLM Wiki／Graph DB：**先不採用。六份文件以 SQLite 關聯表和章節導讀即可追溯；只有資料量、跨文件邊數與多人維護需求明顯增加，才評估 Qdrant／PostgreSQL 或圖資料庫。LLM Wiki 另有摘要過期與把推論寫成原文事實的風險。
- **安全與營運：**若資料來源擴大，加入來源文件雜湊、parser 版本、索引建置報告、API token 用量告警；把文件內容視為不可信輸入以防 prompt injection。這些需配合實際部署與資料治理需求，不應為小型本機專案先引入重型服務。

### 執行離線測試

測試直接讀 `rawdata/` 六份 PDF，不呼叫 OpenAI 或 Voyage API：

```powershell
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

目前測試含六份 PDF 的 parser/profile 整合檢查、路由與引用排序、metadata 費用保護、關聯圖，以及信心閘門拒答檢查（低分、無 rerank、指定條號未命中、等級不符）。

### 索引檢索評測

`eval_questions.template.json` 是 12 題人工標註範例。純本機 BM25 基線不呼叫 embedding 或 reranker API：

```powershell
.venv\Scripts\python.exe -X utf8 eval_retrieval.py eval_questions.template.json --k 6 --bm25-only
```

此專案在 12 題 BM25-only 評測的結果如下；這是候選檢索命中率，不是端到端答案正確率：Hit@6 **50.0%（6/12）**、MRR **0.333**、Top-6 平均涵蓋 **3.08 個不同來源**。

| # | 題目摘要 | 正確來源/條號首次排名 | Hit@6 |
|---:|---|---:|:---:|
| 1 | 台灣規範 3.2.1 可開啟窗戶 | 2 | ✓ |
| 2 | 台灣指引 20.8.6 BSAT 啟用 | 2 | ✓ |
| 3 | CBS 5.1.7 BSC 替代驗證規格 | 未命中 | — |
| 4 | CBS Matrix 3.2.1 標示位置與等級 | 1 | ✓ |
| 5 | CBH 13.2.3.1 clean/dirty corridor 用途 | 1 | ✓ |
| 6 | DRM2 6.6.6 前室位置與壓力 | 未命中 | — |
| 7 | DRM2 6.6.7 排氣系統 | 未命中 | — |
| 8 | DRM Desk Guide 6.6 氣流方向 | 未命中 | — |
| 9 | 台灣規範與 CBS 入口標示比較（需兩來源） | 未命中 | — |
| 10 | CBH containment loss 警示方式 | 未命中 | — |
| 11 | 台灣規範 BSL-3 年度查證測試 | 2 | ✓ |
| 12 | CBS Matrix 3.2.1 英文標示等級 | 2 | ✓ |

因此，BM25-only 對條號／在地題表現較好，但 DRM 設計、跨文件比較和部分英語題還需要改善。Voyage 查詢 embedding 及 reranker 可用時，使用預設混合檢索重跑：

```powershell
.venv\Scripts\python.exe -X utf8 eval_retrieval.py eval_questions.template.json --k 6
.venv\Scripts\python.exe -X utf8 eval_qa.py eval_qa.template.json
```

問答評測逐題輸出完整答案、預期來源命中、概念群命中及總體 pass/source/concept accuracy。這些概念群是人工編寫的簡單字詞檢查，不能代替專家覆核。

信心閘門的離線邏輯檢查確認：低分 → 拒答；缺 rerank 分數 → 拒答；要求條號未出現在證據 → 拒答；等級不符 → 拒答；分數足夠、rerank 存在、條號與等級相符 → 放行。單元測試覆蓋上述五種情況。這檢查的是閘門規則；真實問題的 rerank 分數仍需在 Voyage API 可用時評測。

## 評測與校準

`eval_retrieval.py` 計算 Hit Rate@k、MRR 與來源多樣性。複製 `eval_questions.template.json` 成 `eval_questions.json`，用人工確認的 gold source／條號建立 25–30 題，涵蓋純台灣條文、附錄註釋、台外比較、CBS Matrix 欄位、長說明與 DRM 設計。執行：

```powershell
.venv\Scripts\python.exe eval_retrieval.py eval_questions.json --k 6
```

端到端問答檢查請複製 `eval_qa.template.json` 為 `eval_qa.json` 後執行 `.venv\Scripts\python.exe eval_qa.py eval_qa.json`。範本每份 PDF 至少一題，以人工核對的必要概念和引用來源評分；這是簡單的自動 sanity check，最終法律正確性仍需人工覆核。另有不呼叫 API、直接解析六份 rawdata PDF 的整合測試：

```powershell
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

在建立並標註題庫前，`confidence_threshold` 與 `rerank_score_threshold` 僅為起始值；請依實際命中與誤答結果校準。程式不把不同來源的向量距離直接混比，而是每分區內召回後以 RRF 和 reranker 合併排序。

## 主要檔案

| 檔案 | 職責 |
|---|---|
| `config.yaml` | 文件 Profile、模型、分區配額、切塊與信心門檻 |
| `ingest.py` | PDF 探索、章節／單元建置、metadata、SQLite、分區向量與 BM25 |
| `table_image_parser.py` | Matrix、定義表、符號圖例、內嵌圖像解析 |
| `rag.py` | 路由、混合檢索、關聯擴展、信心閘門、回答及排序引用 |
| `common.py` | 設定、Profile、embedding、雙語分詞 |
| `eval_retrieval.py` | 標註檢索題庫的 Hit@k / MRR 評測 |
| `app.py` | 驗簽、LINE 背景工作與推播 |
| `ask.py` | 命令列提問 |
