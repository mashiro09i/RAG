"""共用設定、Embedding 初始化與中英雙語分詞工具。"""
import logging
import re
from pathlib import Path

import jieba
import yaml
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_voyageai import VoyageAIEmbeddings

jieba.setLogLevel(logging.WARNING)

HERE = Path(__file__).parent          # 專案根目錄（包含 config.yaml、rawdata/ 與 index/）
ROOT = HERE

load_dotenv(HERE / ".env") if (HERE / ".env").exists() else load_dotenv(ROOT / ".env")

CFG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
INDEX_DIR = HERE / CFG["index_dir"]
RAWDATA_DIR = ROOT / CFG.get("rawdata_dir", "rawdata")
PARTITIONS = ("tw_core", "en_standard", "en_handbook")

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def get_embeddings():
    """依 config.yaml 的 embedding_model 自動選擇 Voyage 或 OpenAI，確保建索引與查詢一致。"""
    model = CFG["embedding_model"]
    if model.startswith("voyage-"):
        return VoyageAIEmbeddings(model=model, batch_size=CFG.get("ingest_batch_size", 64))
    return OpenAIEmbeddings(
        model=model,
        dimensions=CFG.get("embedding_dimensions", 1536),
        check_embedding_ctx_length=False,
    )


def get_document_profile(filename: str) -> dict:
    """Return the explicit per-document parsing and retrieval policy from config."""
    profiles = CFG.get("document_profiles", {})
    for pattern, profile in profiles.items():
        if pattern.lower() in filename.lower():
            return {"doc_id": pattern, **profile}
    return {
        "doc_id": filename,
        "partition": "en_handbook",
        "doc_role": "en_reference",
        "lang": "en",
        "content_type": "narrative",
        "priority": 0.6,
        "section_regex": r"^(?:CHAPTER\s+\d+|\d+(?:\.\d+){1,3}\s+\S.*)$",
        "related_documents": [],
    }


def tokenize_bilingual(text: str) -> list[str]:
    """中英雙語 BM25 分詞：保留英文/規格代碼（如 BSL-3、DRM2.1），中文以 jieba 搜尋模式切詞。"""
    lowered = text.lower()
    tokens = _EN_TOKEN_RE.findall(lowered)
    for run in _CJK_RUN_RE.findall(text):
        for seg in jieba.cut_for_search(run):
            seg = seg.strip()
            if seg:
                tokens.append(seg)
    return tokens
