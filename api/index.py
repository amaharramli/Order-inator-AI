import base64
import io
import json
import os
import urllib.parse
from typing import List, Optional

from aiogram import Bot, Dispatcher, F, types as tg_types
from aiogram.filters import CommandStart
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://order-inator.vercel.app")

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


def extract_receipt_items(image_bytes: bytes, mime_type: str) -> ParsedReceipt:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            (
                "Bu çekdəki bütün yemək və içki mövqelərini çıxar. "
                "Əgər yemək bir neçə dəfə sifariş edilibsə (məsələn, 'Düyü 4x20.00' və ya 'Düyü (4)'), "
                "quantity=4 və unit_price=5.00 (BİR porsiyanın qiyməti) kimi göstər. "
                "'Cəmi', 'Yekun', 'Subtotal', 'Vergi', 'Servis' sətirlərini items siyahısına daxil etmə — "
                "əgər çekdə xidmət haqqı faizi (Servis haqqı / Service charge / ƏDV) varsa, "
                "onu rəqəm kimi service_fee_percent sahəsinə yaz. id-ləri 1-dən başlayaraq ardıcıl təyin et."
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ParsedReceipt,
            temperature=0.1,
        ),
    )
    return ParsedReceipt.model_validate_json(response.text)


@dp.message(CommandStart())
async def cmd_start(message: tg_types.Message):
    keyboard = tg_types.InlineKeyboardMarkup(
        inline_keyboard=[
            [
                tg_types.InlineKeyboardButton(
                    text="🧾 Hesab bölüşdürücünü aç",
                    web_app=tg_types.WebAppInfo(url=WEBAPP_URL),
                )
            ]
        ]
    )
    await message.answer(
        "Salam! Mən Order-inator — restoran hesablarını ədalətli bölüşdürən süni intellekt agentiyəm.\n\n"
        "📸 Çekin şəklini birbaşa bu çata göndərə bilərsiniz və ya aşağıdakı düyməyə toxunub "
        "kameradan çəkərək kimin nə yediyini qeyd edə bilərsiniz.",
        reply_markup=keyboard,
    )


async def _process_dm_receipt(message: tg_types.Message, file_obj, mime_type: str):
    if not client:
        await message.answer("❌ GEMINI_API_KEY təyin edilməyib.")
        return

    wait_msg = await message.answer(
        "⏳ Çekin şəkli qəbul edildi! Süni intellekt təamları və qiymətləri oxuyur..."
    )
    try:
        buffer = io.BytesIO()
        await message.bot.download(file_obj, destination=buffer)
        image_bytes = buffer.getvalue()

        parsed = extract_receipt_items(image_bytes, mime_type)
        if not parsed.items:
            await wait_msg.edit_text(
                "⚠️ Çekdə heç bir təam tapılmadı. Zəhmət olmasa daha aydın şəkil göndərin."
            )
            return

        payload_json = parsed.model_dump_json()
        encoded = base64.urlsafe_b64encode(payload_json.encode("utf-8")).decode("ascii")
        sep = "&" if "?" in WEBAPP_URL else "?"
        prefill_url = f"{WEBAPP_URL}{sep}prefill={urllib.parse.quote(encoded)}"

        lines = ["✅ Çek uğurla oxundu!\n"]
        for item in parsed.items:
            row_total = round(item.quantity * item.unit_price, 2)
            lines.append(
                f"• {item.name} — {item.quantity:g} × {item.unit_price} = {row_total} {parsed.currency}"
            )
        if parsed.service_fee_percent > 0:
            lines.append(f"\n💼 Servis haqqı / ƏDV: {parsed.service_fee_percent}%")
        lines.append("\nİndi aşağıdakı düyməyə toxunub kimin nə yediyini qeyd edin:")

        keyboard = tg_types.InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    tg_types.InlineKeyboardButton(
                        text="🧾 Təamları bölüşdür",
                        web_app=tg_types.WebAppInfo(url=prefill_url),
                    )
                ]
            ]
        )
        await wait_msg.edit_text("\n".join(lines), reply_markup=keyboard)
    except Exception as e:
        await wait_msg.edit_text(f"❌ Çekin tanınması zamanı xəta: {e}")


@dp.message(F.photo)
async def handle_receipt_photo(message: tg_types.Message):
    await _process_dm_receipt(message, message.photo[-1], "image/jpeg")


@dp.message(F.document)
async def handle_receipt_document(message: tg_types.Message):
    mime = message.document.mime_type or ""
    if not mime.startswith("image/"):
        await message.answer("⚠️ Zəhmət olmasa çekin şəklini (foto və ya şəkil faylı) göndərin.")
        return
    await _process_dm_receipt(message, message.document, mime)


app = FastAPI(title="Order-inator Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def serve_webapp():
    for candidate in (
        os.path.join(BASE_DIR, "templates", "index.html"),
        os.path.join(os.getcwd(), "templates", "index.html"),
    ):
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
    raise HTTPException(status_code=500, detail="templates/index.html tapılmadı")


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "gemini_configured": bool(GEMINI_API_KEY),
        "bot_configured": bool(BOT_TOKEN),
    }


@app.post("/api/webhook")
async def telegram_webhook(request: Request):
    if not BOT_TOKEN:
        return {"ok": False, "error": "BOT_TOKEN tapılmadı"}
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
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY təyin edilməyib")
    image_bytes = await file.read()
    mime_type = file.content_type or "image/jpeg"
    try:
        return extract_receipt_items(image_bytes, mime_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Çekin tanınması zamanı xəta: {e}")


@app.post("/api/calculate")
async def calculate_split_endpoint(req: CalculateRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY təyin edilməyib")

    items_map = {item.id: item for item in req.items}
    valid_names = [p.name.strip() for p in req.people if p.name.strip()]
    if not valid_names:
        raise HTTPException(status_code=400, detail="Ən azı bir iştirakçı əlavə edin")

    tool_trace: List[str] = ["extract_receipt_items (tamamlandı)"]
    final_result: dict = {}

    def audit_portions(allocations_json: str) -> dict:
        tool_trace.append("audit_portions")
        try:
            allocations = json.loads(allocations_json)
        except Exception as exc:
            return {"status": "error", "message": f"Yanlış JSON formatı: {exc}"}

        assigned_per_item = {item_id: 0.0 for item_id in items_map}
        errors = []

        for entry in allocations:
            item_id = int(entry.get("item_id", -1))
            portions = float(entry.get("portions", 0))
            consumers = [c.strip() for c in entry.get("consumers", []) if c.strip()]

            if item_id not in items_map:
                errors.append(f"Naməlum item_id={item_id}")
                continue
            if portions <= 0 or not consumers:
                errors.append(f"item_id={item_id} üçün porsiya və iştirakçıları qeyd edin")
                continue
            for c in consumers:
                if c not in valid_names:
                    errors.append(f"'{c}' adlı iştirakçı siyahıda yoxdur: {valid_names}")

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
                    label += f" ({portions:g} pors.)"
                if len(consumers) > 1:
                    label += f" [{len(consumers)} nəfərə]"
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
        "Sən restoran çeklərini dəqiq bölüşdürən süni intellekt agentisən. "
        "Sənə çekdəki təamların siyahısı (id, ad və porsiya sayı) və hər bir iştirakçının qeydləri verilib.\n"
        "Fəaliyyət alqoritmin:\n"
        "1. İştirakçıların qeydlərini çekdəki təamlarla uyğunlaşdır (hərf səhvlərini, qısaltmaları, 'X ilə yarıbayarı', 'hamıya' ifadələrini nəzərə al).\n"
        "2. MÜTLƏQ `audit_portions` alətini çağır və tam bölüşdürmə JSON-unu ötür.\n"
        "3. Əgər `audit_portions` status='blocked' qaytararsa (bölüşdürülməmiş və ya artıq porsiya varsa), "
        "`calculate_final_split` alətini ÇAĞIRMA — dərhal dayan və Azərbaycan dilində nəzakətlə "
        "hansı yeməklərin və neçə porsiyanın hələ bölüşdürülmədiyini yaz.\n"
        "4. Yalnız `audit_portions` status='ok' qaytardıqda `calculate_final_split` alətini çağır."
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
            model="gemini-3.8-flash", contents=contents, config=config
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
    return {"status": "incomplete", "message": "Hesablamanı tamamlamaq mümkün olmadı.", "tool_trace": tool_trace}


@app.post("/api/send-to-chat")
async def send_to_chat(req: SendToChatRequest):
    if not BOT_TOKEN:
        raise HTTPException(status_code=500, detail="BOT_TOKEN təyin edilməyib")
    bot = Bot(token=BOT_TOKEN)
    try:
        await bot.send_message(chat_id=req.telegram_user_id, text=req.summary_text)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        await bot.session.close()
