"""命令列測試：python ask.py "生物安全櫃多久要認證一次？" """
import sys
from rag import load_chain, format_reply

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

question = " ".join(sys.argv[1:]) or "生物安全櫃多久要認證一次？"
text, sources = load_chain()(question)
print(format_reply(text, sources))
