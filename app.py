"""LINE Bot webhook。啟動：uvicorn app:app --port 8000"""
import logging
import os
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (ApiClient, Configuration, MessagingApi,
                                  PushMessageRequest, ReplyMessageRequest, TextMessage as ReplyText)
from linebot.v3.webhooks import MessageEvent, TextMessageContent
import common  # noqa: F401  (載入 .env)
from rag import load_chain, format_reply

app = FastAPI()
logger = logging.getLogger("rag-linebot")
parser = WebhookParser(os.getenv("LINE_CHANNEL_SECRET", ""))
line_conf = Configuration(access_token=os.getenv("LINE_CHANNEL_ACCESS_TOKEN", ""))
_answer = None  # 第一次收到訊息時才載入索引與模型


def get_answer():
    global _answer
    if _answer is None:
        _answer = load_chain()
    return _answer


def _process_query(question: str, reply_token: str, target_id: str | None, acknowledged: bool):
    """Run slow RAG work outside the webhook response and never expose internals to LINE users."""
    try:
        text, sources = get_answer()(question)
        reply = format_reply(text, sources)[:5000]
    except Exception:
        logger.exception("RAG request failed")
        reply = "系統目前無法完成檢索，請稍後再試。"
    try:
        with ApiClient(line_conf) as client:
            api = MessagingApi(client)
            message = [ReplyText(text=reply)]
            if target_id:
                api.push_message(PushMessageRequest(to=target_id, messages=message))
            elif not acknowledged:
                api.reply_message(ReplyMessageRequest(reply_token=reply_token, messages=message))
    except Exception:
        logger.exception("Unable to deliver RAG response")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/callback")
async def callback(request: Request, background_tasks: BackgroundTasks):
    body = (await request.body()).decode("utf-8")
    try:  # 驗簽：簽章不對就丟 InvalidSignatureError
        events = parser.parse(body, request.headers.get("X-Line-Signature", ""))
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid signature")

    for event in events:
        if isinstance(event, MessageEvent) and isinstance(event.message, TextMessageContent):
            source = getattr(event, "source", None)
            target_id = (getattr(source, "user_id", None) or getattr(source, "group_id", None) or getattr(source, "room_id", None))
            acknowledged = False
            if target_id:
                try:
                    with ApiClient(line_conf) as client:
                        MessagingApi(client).reply_message(ReplyMessageRequest(
                            reply_token=event.reply_token,
                            messages=[ReplyText(text="收到，正在檢索相關規範與來源…")]))
                    acknowledged = True
                except Exception:
                    logger.exception("Unable to acknowledge LINE webhook event")
            background_tasks.add_task(_process_query, event.message.text, event.reply_token, target_id, acknowledged)
    return "OK"
