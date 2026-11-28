import json
import os
from typing import List, Optional

from aiogram import Bot, Dispatcher, types as tg_types
from aiogram.filters import CommandStart
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://order-inator-git-main-daenbyyy.vercel.app")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
dp = Dispatcher()


class ReceiptItem(BaseModel):
    id: int
    name: str
    quantity: float = Field(default=1.0)
    unit_price: float


class ParsedReceipt(BaseModel):
    items: List[ReceiptItem]
    service_fee_percent: float = Field(default=0.0)
    currency: str = Field(default="AZN")


class PersonOrder(BaseModel):
    name: str
    notes: str


class CalculateRequest(BaseModel):
    items: List[ReceiptItem]
    service_fee_percent: float = 0.0
    currency: str = "AZN"
    people: List[PersonOrder]
    telegram_user_id: Optional[int] = None


class SendToChatRequest(BaseModel):
    telegram_user_id: int
    summary_text: str


@dp.message(CommandStart())
async def cmd_start(message: tg_types.Message):
    keyboard = tg_types.InlineKeyboardMarkup(
        inline_keyboard=[
            [
                tg_types.InlineKeyboardButton(
                    text="🧾 Открыть сплиттер чеков",
                    web_app=tg_types.WebAppInfo(url=WEBAPP_URL),
                )
            ]
        ]
    )
    await message.answer(
        "Привет! Я Order-inator — ИИ-агент для честного деления чеков.\n\n"
        "Нажми кнопку ниже, загрузи фото чека, впиши друзей и кто что ел — "
        "я проверю, чтобы не осталось ни одной «висящей» порции.",
        reply_markup=keyboard,
    )


app = FastAPI(title="Order-inator Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_receipt_items(image_bytes: bytes, mime_type: str) -> ParsedReceipt:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            (
                "Извлеки все позиции блюд и напитков из этого чека. "
                "Если блюдо заказано несколько раз (например, 'Рис 4x20.00' или 'Рис (4)'), "
                "укажи quantity=4 и unit_price=5.00 (цену за ОДНУ порцию). "
                "Не включай строки 'Итого', 'Subtotal', 'Налог', 'Сервис' в список items — "
                "если в чеке есть процент за обслуживание (Servis haqqı / Service charge / НДС), "
                "запиши его числом в service_fee_percent. Присвой id по порядку с 1."
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ParsedReceipt,
            temperature=0.1,
        ),
    )
    return ParsedReceipt.model_validate_json(response.text)


@app.get("/")
async def serve_webapp():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.post("/api/webhook")
async def telegram_webhook(request: Request):
    if not BOT_TOKEN:
        return {"ok": False, "error": "BOT_TOKEN missing"}
    bot = Bot(token=BOT_TOKEN)
    try:
        data = await request.json()
        update = tg_types.Update.model_validate(data, context={"bot": bot})
        await dp.feed_update(bot, update)
        return {"ok": True}
    finally:
        await bot.session.close()


@app.post("/api/parse", response_model=ParsedReceipt)
async def parse_receipt_endpoint(file: UploadFile = File(...)):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY не задан")
    image_bytes = await file.read()
    mime_type = file.content_type or "image/jpeg"
    try:
        return extract_receipt_items(image_bytes, mime_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка распознавания чека: {e}")


@app.post("/api/calculate")
async def calculate_split_endpoint(req: CalculateRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY не задан")

    items_map = {item.id: item for item in req.items}
    valid_names = [p.name.strip() for p in req.people if p.name.strip()]
    if not valid_names:
        raise HTTPException(status_code=400, detail="Добавьте хотя бы одного человека")

    tool_trace: List[str] = ["extract_receipt_items (completed)"]
    final_result: dict = {}

    def audit_portions(allocations_json: str) -> dict:
        tool_trace.append("audit_portions")
        try:
            allocations = json.loads(allocations_json)
        except Exception as exc:
            return {"status": "error", "message": f"Некорректный JSON: {exc}"}

        assigned_per_item = {item_id: 0.0 for item_id in items_map}
        errors = []

        for entry in allocations:
            item_id = int(entry.get("item_id", -1))
            portions = float(entry.get("portions", 0))
            consumers = [c.strip() for c in entry.get("consumers", []) if c.strip()]

            if item_id not in items_map:
                errors.append(f"Неизвестный item_id={item_id}")
                continue
            if portions <= 0 or not consumers:
                errors.append(f"Укажите порции и участников для item_id={item_id}")
                continue
            for c in consumers:
                if c not in valid_names:
                    errors.append(f"Участник '{c}' отсутствует в списке: {valid_names}")

            assigned_per_item[item_id] += portions

        missing = []
        overflow = []
        for item_id, item in items_map.items():
            diff = round(item.quantity - assigned_per_item[item_id], 4)
            if diff > 0.001:
                missing.append(
                    {
                        "item_id": item_id,
                        "name": item.name,
                        "total_portions": item.quantity,
                        "assigned_portions": assigned_per_item[item_id],
                        "remaining_portions": diff,
                        "remaining_cost": round(diff * item.unit_price, 2),
                    }
                )
            elif diff < -0.001:
                overflow.append(
                    {
                        "item_id": item_id,
                        "name": item.name,
                        "total_portions": item.quantity,
                        "assigned_portions": assigned_per_item[item_id],
                    }
                )

        if errors or missing or overflow:
            return {
                "status": "blocked",
                "errors": errors,
                "missing_items": missing,
                "overflow_items": overflow,
            }

        return {"status": "ok", "verified_allocations": allocations}

    def calculate_final_split(verified_allocations_json: str) -> dict:
        tool_trace.append("calculate_final_split")
        allocations = json.loads(verified_allocations_json)

        subtotals = {name: 0.0 for name in valid_names}
        details = {name: [] for name in valid_names}

        for entry in allocations:
            item = items_map[int(entry["item_id"])]
            portions = float(entry["portions"])
            consumers = [c.strip() for c in entry["consumers"]]
            cost_block = portions * item.unit_price
            share_per_person = cost_block / len(consumers)

            for person in consumers:
                subtotals[person] += share_per_person
                label = f"{item.name}"
                if portions != 1:
                    label += f" ({portions:g} порц.)"
                if len(consumers) > 1:
                    label += f" [на {len(consumers)}-х]"
                details[person].append(
                    {"label": label, "amount": round(share_per_person, 2)}
                )

        multiplier = 1.0 + (req.service_fee_percent / 100.0)
        expected_grand_total = round(
            sum(i.quantity * i.unit_price for i in req.items) * multiplier, 2
        )

        people_results = []
        running_total = 0.0
        for name in valid_names:
            sub = round(subtotals[name], 2)
            total = round(subtotals[name] * multiplier, 2)
            running_total = round(running_total + total, 2)
            people_results.append(
                {
                    "name": name,
                    "subtotal": sub,
                    "service_fee": round(total - sub, 2),
                    "total": total,
                    "items": details[name],
                }
            )

        drift = round(expected_grand_total - running_total, 2)
        if abs(drift) >= 0.01 and people_results:
            richest = max(people_results, key=lambda x: x["total"])
            richest["total"] = round(richest["total"] + drift, 2)

        nonlocal final_result
        final_result = {
            "status": "success",
            "currency": req.currency,
            "service_fee_percent": req.service_fee_percent,
            "grand_total": expected_grand_total,
            "people": people_results,
            "tool_trace": tool_trace,
        }
        return final_result

    system_prompt = (
        "Ты — точный ИИ-агент для деления ресторанных чеков. "
        "Тебе дан список позиций из чека (с id, названием и количеством порций) и заметки каждого участника.\n"
        "Твой алгоритм действий:\n"
        "1. Сопоставь заметки людей с позициями чека (учитывай опечатки, сокращения, 'пополам с X', 'на всех').\n"
        "2. ОБЯЗАТЕЛЬНО вызови инструмент `audit_portions`, передав полный JSON распределения.\n"
        "3. Если `audit_portions` вернул status='blocked' (остались нераспределенные порции или перебор), "
        "НЕ вызывай `calculate_final_split` — сразу остановись и вежливо напиши на русском языке, "
        "какие именно блюда и сколько порций еще не распределены.\n"
        "4. Только если `audit_portions` вернул status='ok', вызови `calculate_final_split`."
    )

    user_payload = json.dumps(
        {
            "receipt_items": [i.model_dump() for i in req.items],
            "people_notes": [p.model_dump() for p in req.people],
        },
        ensure_ascii=False,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_payload)])]
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[audit_portions, calculate_final_split],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    for _ in range(4):
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=contents, config=config
        )
        if not response.function_calls:
            if final_result:
                return final_result
            return {
                "status": "incomplete",
                "message": response.text,
                "tool_trace": tool_trace,
            }

        contents.append(response.candidates[0].content)
        fn_responses = []
        for fc in response.function_calls:
            if fc.name == "audit_portions":
                res = audit_portions(**fc.args)
            elif fc.name == "calculate_final_split":
                res = calculate_final_split(**fc.args)
            else:
                res = {"error": f"Unknown tool {fc.name}"}
            fn_responses.append(
                types.Part.from_function_response(name=fc.name, response=res)
            )
        contents.append(types.Content(role="user", parts=fn_responses))

    if final_result:
        return final_result
    return {"status": "incomplete", "message": "Не удалось завершить расчет.", "tool_trace": tool_trace}


@app.post("/api/send-to-chat")
async def send_to_chat(req: SendToChatRequest):
    if not BOT_TOKEN:
        raise HTTPException(status_code=500, detail="BOT_TOKEN не задан")
    bot = Bot(token=BOT_TOKEN)
    try:
        await bot.send_message(chat_id=req.telegram_user_id, text=req.summary_text)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        await bot.session.close()
