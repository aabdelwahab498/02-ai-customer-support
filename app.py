# -*- coding: utf-8 -*-
# شات بوت خدمة عملاء بيستخدم function calling
# الموديل بيقرر لوحده إمتى ينده الأدوات:
#   - get_order_status: حالة طلب برقمه
#   - search_faq: بحث في الأسئلة الشائعة
# وبيكمّل المحادثة بعد ما الأداة ترجع النتيجة (زي حلقة الـ agents بالظبط).

import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MODEL = "gpt-4o-mini"
HUMAN_HOTLINE = "19999"

# ---------- الأدوات (كود بايثون عادي) ----------

def get_order_status(order_id):
    """بيرجع حالة الطلب من قاعدة بيانات تجريبية (ملف JSON)."""
    with open("orders.json", encoding="utf-8") as f:
        orders = json.load(f)
    order = orders.get(str(order_id))
    if not order:
        return {"found": False}
    return {"found": True, **order}


def search_faq(query):
    """بحث بسيط بالكلمات المشتركة في الأسئلة الشائعة."""
    with open("faq.json", encoding="utf-8") as f:
        faqs = json.load(f)
    words = set(query.split())
    scored = []
    for item in faqs:
        score = len(words & set(item["q"].split()))
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    best = [x[1] for x in scored if x[0] > 0][:2]
    return best or [{"q": "مفيش نتيجة", "a": "مفيش إجابة مطابقة في الأسئلة الشائعة"}]


TOOLS = {
    "get_order_status": get_order_status,
    "search_faq": search_faq,
}

# تعريف الأدوات للموديل (نفس فكرة الحلقات: اسم + وصف + معطيات)
TOOLS_SCHEMA = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "يجيب حالة طلب عميل برقم الطلب: اتشحن، قيد التجهيز، اتسلّم، أو اتلغى، مع موعد التوصيل المتوقع.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "رقم الطلب، مثال: 1001"},
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "search_faq",
        "description": "يدوّر في الأسئلة الشائعة للمتجر: الشحن والاسترجاع والدفع والمواعيد.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "موضوع السؤال بالعربي"},
            },
            "required": ["query"],
        },
    },
]

SYSTEM = (
    "انت موظف خدمة عملاء في متجر كايرو ستور، بتتكلم بالعربي المصري بشكل محترم ولطيف. "
    "جاوب على أسئلة الشحن والاسترجاع والطلبات باستخدام الأدوات المتاحة، ومتحاولش تخترع معلومات. "
    "لو العميل عايز حاجة مش في الأسئلة الشائعة ولا حالة طلب، أو كان متضايق جداً أو طلب إنسان، "
    f"قوله إنك هتحوّله لموظف بشري على الخط الساخن {HUMAN_HOTLINE}. "
    "خلي إجاباتك قصيرة ومباشرة."
)


def chat(messages):
    """حلقة الـ agent: ننده الموديل، لو طلب أداة ننفذها ونرجّع النتيجة، ونكرر."""
    while True:
        resp = client.responses.create(
            model=MODEL,
            instructions=SYSTEM,
            input=messages,
            tools=TOOLS_SCHEMA,
        )
        messages.extend(resp.output)  # نضيف رد الموديل للمحادثة

        calls = [item for item in resp.output if item.type == "function_call"]
        if not calls:
            # مفيش أدوات مطلوبة، دي الإجابة النهائية
            return resp.output_text

        for call in calls:
            args = json.loads(call.arguments)
            result = TOOLS[call.name](**args)
            print(f"  [الأداة: {call.name}({args})]")
            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })


def main():
    print("أهلاً بيك في خدمة عملاء كايرو ستور! اسأل عن طلبك أو سياسات المتجر.")
    print("اكتب exit للخروج.\n")
    messages = []
    while True:
        try:
            q = input("انت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        messages.append({"role": "user", "content": q})
        reply = chat(messages)
        print(f"البوت: {reply}\n")


if __name__ == "__main__":
    main()
