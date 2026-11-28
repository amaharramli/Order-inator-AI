import asyncio
import base64
import io
import json
import logging
import os
import time
import urllib.parse
from typing import List, Optional

import httpx
from aiogram import Bot, Dispatcher, F, types as tg_types
from aiogram.filters import CommandStart
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger("order-inator")
logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://order-inator.vercel.app")

# Без глобального http timeout: таймаут задаётся на каждый запрос отдельно (см. generate_with_fallback).
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
dp = Dispatcher()

# Порядок: основная -> самая быстрая -> резервная.
# gemini-2.5-* закрыты для новых проектов (404), поэтому только актуальные модели.
MODEL_CHAIN = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"]
PER_ATTEMPT_MS = 20_000  # API не принимает меньше 10 000 мс
TOTAL_BUDGET_S = 50  # общий бюджет на один HTTP-запрос при maxDuration=60
MIN_ATTEMPT_S = 10
FALLBACK_CODES = {404, 429, 500, 502, 503, 504}

FRIENDLY_PARSE_ERROR = "Çek tanınmadı. Bir az sonra yenidən cəhd edin və ya daha aydın şəkil yükləyin."
FRIENDLY_CALC_ERROR = "Hesablama zamanı xəta baş verdi. Bir az sonra yenidən cəhd edin."
# Временно True: добавляет в сообщение об ошибке короткую техническую причину. После отладки поставьте False.
SHOW_ERROR_DETAILS = True


def _short_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    return text[:220]


def _as_json(value):
    """Принимает JSON-строку, список или словарь (модель иногда передаёт не строку) и возвращает список распределений."""
    if isinstance(value, dict):
        for key in ("verified_allocations", "allocations"):
            if isinstance(value.get(key), list):
                return value[key]
        return value
    if isinstance(value, list):
        return value
    parsed = json.loads(value)
    if isinstance(parsed, dict):
        for key in ("verified_allocations", "allocations"):
            if isinstance(parsed.get(key), list):
                return parsed[key]
    return parsed


class ExtractedItem(BaseModel):
    id: int
    name: str
    quantity: float = Field(default=1.0)
    unit_price: float


class ExtractedReceipt(BaseModel):
    items: List[ExtractedItem]
    service_fee_percent: float = Field(default=0.0)
    currency: str = Field(default="AZN")


class ReceiptItem(BaseModel):
    id: int
    name: str
    quantity: float = Field(default=1.0)
    unit_price: float
    assigned_to: str = Field(default="")


class ParsedReceipt(BaseModel):
    items: List[ReceiptItem]
    service_fee_percent: float = Field(default=0.0)
    currency: str = Field(default="AZN")


class CalculateRequest(BaseModel):
    items: List[ReceiptItem]
    service_fee_percent: float = 0.0
    currency: str = "AZN"
    participants: List[str] = Field(default_factory=list)
    telegram_user_id: Optional[int] = None


class SendToChatRequest(BaseModel):
    telegram_user_id: int
    summary_text: str


CURRENCY_MAP = {
    "₽": "RUB",
    "$": "USD",
    "€": "EUR",
    "₼": "AZN",
    "₺": "TRY",
    "RUB": "RUB",
    "USD": "USD",
    "EUR": "EUR",
    "TRY": "TRY",
    "AZN": "AZN",
}


def normalize_currency(value: Optional[str]) -> str:
    raw = (value or "").strip()
    if not raw:
        return "AZN"
    return CURRENCY_MAP.get(raw) or CURRENCY_MAP.get(raw.upper()) or "AZN"


def _thinking_variants():
    """Минимальный thinking для скорости. Если SDK/модель параметр не принимает — пробуем следующий вариант."""
    variants = []
    try:
        variants.append(types.ThinkingConfig(thinking_level="minimal"))
    except Exception:
        pass
    try:
        variants.append(types.ThinkingConfig(thinking_budget=0))
    except Exception:
        pass
    variants.append(None)
    return variants


async def generate_with_fallback(
    contents,
    *,
    config_kwargs: dict,
    deadline: Optional[float] = None,
):
    """Вызов Gemini с цепочкой моделей. deadline — абсолютное время (time.monotonic()), общее на весь запрос."""
    if client is None:
        raise RuntimeError("GEMINI_API_KEY təyin edilməyib")
    if deadline is None:
        deadline = time.monotonic() + TOTAL_BUDGET_S

    last_err: Optional[BaseException] = None
    for model in MODEL_CHAIN:
        for thinking in _thinking_variants():
            remaining = deadline - time.monotonic()
            if remaining < MIN_ATTEMPT_S:
                raise TimeoutError("Vaxt limiti bitdi") from last_err
            timeout_ms = int(min(PER_ATTEMPT_MS, remaining * 1000))

            cfg = dict(config_kwargs)
            cfg["http_options"] = types.HttpOptions(timeout=timeout_ms)
            if thinking is not None:
                cfg["thinking_config"] = thinking

            try:
                return await client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg),
                )
            except genai_errors.APIError as exc:
                last_err = exc
                logger.warning("Gemini %s failed: %s %s", model, exc.code, exc)
                if exc.code == 400 and thinking is not None:
                    continue  # та же модель, другой вариант thinking
                if exc.code in FALLBACK_CODES:
                    break  # следующая модель
                raise
            except (
                asyncio.TimeoutError,
                TimeoutError,
                httpx.TimeoutException,
                httpx.TransportError,
            ) as exc:
                last_err = exc
                logger.warning("Gemini %s network/timeout: %r", model, exc)
                break
    raise last_err or RuntimeError("Gemini cavab vermədi")


PARSE_PROMPT = (
    "Çekdəki yemək və içkiləri JSON kimi çıxar. "
    "Çekdə valyuta göstərilibsə (məs: RUB, USD, EUR, TRY, AZN və ya ₽, $, €, ₼), onu currency sahəsinə ISO kodu kimi yaz (məs: RUB, USD, AZN); "
    "əgər çekdə valyuta ümumiyyətlə göstərilməyibsə, currency='AZN' yaz. "
    "Çoxlu porsiya varsa (məs: 'Düyü 4x20.00'), quantity=4, unit_price=5.00 (1 porsiya qiyməti) yaz. "
    "Əgər çekdə 'Сумма/Məbləğ' sütunu sətir üzrə ümumi məbləği göstərirsə, unit_price = sətir məbləği / quantity olmalıdır. "
    "'Cəmi', 'Subtotal', 'Vergi', 'Servis', 'Всего', 'Итого' sətirlərini items-ə salma; "
    "servis/ƏDV faizi varsa service_fee_percent sahəsinə yaz, yoxdursa 0 yaz. id 1-dən başlasın. "
    "Rəqəmləri və adları çekdəki kimi dəqiq oxu."
)


async def extract_receipt_items(image_bytes: bytes, mime_type: str) -> ParsedReceipt:
    response = await generate_with_fallback(
        [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            PARSE_PROMPT,
        ],
        config_kwargs=dict(
            response_mime_type="application/json",
            response_schema=ExtractedReceipt,
            temperature=0.1,
        ),
    )
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ExtractedReceipt):
        extracted = parsed
    else:
        extracted = ExtractedReceipt.model_validate_json(response.text)

    return ParsedReceipt(
        items=[
            ReceiptItem(
                id=i.id,
                name=i.name,
                quantity=i.quantity,
                unit_price=i.unit_price,
                assigned_to="",
            )
            for i in extracted.items
        ],
        service_fee_percent=extracted.service_fee_percent,
        currency=normalize_currency(extracted.currency),
    )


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
        "hər təamın qarşısında kimin yediyini qeyd edə bilərsiniz.",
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

        parsed = await extract_receipt_items(image_bytes, mime_type)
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
        lines.append("\nİndi aşağıdakı düyməyə toxunub hər təamın yanındakı xanada adları seçin:")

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
    except Exception:
        logger.exception("DM receipt processing failed")
        await wait_msg.edit_text(f"❌ {FRIENDLY_PARSE_ERROR}")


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
        "models": MODEL_CHAIN,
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
        return await extract_receipt_items(image_bytes, mime_type)
    except Exception:
        logger.exception("/api/parse failed")
        raise HTTPException(status_code=502, detail=FRIENDLY_PARSE_ERROR)


@app.post("/api/calculate")
async def calculate_split_endpoint(req: CalculateRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY təyin edilməyib")

    items_map = {item.id: item for item in req.items}
    valid_names = list(dict.fromkeys([n.strip() for n in req.participants if n.strip()]))
    active_currency = normalize_currency(req.currency)

    tool_trace: List[str] = ["extract_receipt_items (tamamlandı)"]
    final_result: dict = {}

    def audit_portions(allocations_json: str) -> dict:
        """Porsiya bölgüsünü yoxlayır. allocations_json: [{"item_id": 1, "portions": 1.0, "consumers": ["Əli"]}] formatında JSON sətri."""
        tool_trace.append("audit_portions")
        try:
            allocations = _as_json(allocations_json)
            if not isinstance(allocations, list):
                raise ValueError("massiv gözlənilirdi")
        except Exception as exc:
            return {"status": "error", "message": f"Yanlış JSON formatı: {exc}"}

        assigned_per_item = {item_id: 0.0 for item_id in items_map}
        problems = []

        for entry in allocations:
            item_id = int(entry.get("item_id", -1))
            portions = float(entry.get("portions", 0))
            consumers = [c.strip() for c in entry.get("consumers", []) if c.strip()]

            if item_id not in items_map:
                problems.append(f"Naməlum item_id={item_id}")
                continue
            if portions <= 0 or not consumers:
                problems.append(f"'{items_map[item_id].name}' üçün porsiya və adları qeyd edin")
                continue

            for c in consumers:
                if c not in valid_names:
                    valid_names.append(c)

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
                        "currency": active_currency,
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

        if problems or missing or overflow:
            return {
                "status": "blocked",
                "errors": problems,
                "missing_items": missing,
                "overflow_items": overflow,
            }

        return {"status": "ok", "verified_allocations": allocations}

    def calculate_final_split(verified_allocations_json: str) -> dict:
        """Yoxlanılmış bölgü əsasında yekun hesabı çıxarır. verified_allocations_json: audit_portions-dan qayıdan verified_allocations massivi (JSON sətri)."""
        tool_trace.append("calculate_final_split")
        allocations = _as_json(verified_allocations_json)

        all_people = list(valid_names)
        for entry in allocations:
            for c in entry.get("consumers", []):
                name = c.strip()
                if name and name not in all_people:
                    all_people.append(name)

        subtotals = {name: 0.0 for name in all_people}
        details = {name: [] for name in all_people}

        for entry in allocations:
            item = items_map[int(entry["item_id"])]
            portions = float(entry["portions"])
            consumers = [c.strip() for c in entry["consumers"] if c.strip()]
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
        for name in all_people:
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
            "currency": active_currency,
            "service_fee_percent": req.service_fee_percent,
            "grand_total": expected_grand_total,
            "people": people_results,
            "tool_trace": tool_trace,
        }
        return final_result

    system_prompt = (
        f"Sən restoran çeklərini dəqiq bölüşdürən süni intellekt agentisən. Aktiv valyuta: {active_currency}.\n"
        "Sənə hər bir təam və onun yanındakı `assigned_to` xanasında yazılmış adlar siyahısı verilib.\n"
        "Fəaliyyət alqoritmin:\n"
        "1. Hər təam üçün `assigned_to` xanasını oxu:\n"
        "   - Əgər adlar vergüllə yazılıbsa (məs: 'Əli, Murad'), həmin təamın bütün porsiyalarını (quantity) bu şəxslər arasında bərabər böl.\n"
        "   - Əgər 'Hamı' yazılıbsa, `participants` siyahısındakı bütün iştirakçıları consumers kimi götür.\n"
        "   - Əgər porsiya sayı göstərilibsə (məs: 'Əli (2), Murad (1)'), uyğun olaraq 2 ayrı qeyd yarat.\n"
        "   - Əgər `assigned_to` boşdursa, həmin təam üçün heç nə əlavə etmə ki, `audit_portions` onu aşkar etsin.\n"
        "2. MÜTLƏQ `audit_portions` alətini çağır və JSON massivini ötür: "
        "[{\"item_id\": 1, \"portions\": 1.0, \"consumers\": [\"Əli\", \"Murad\"]}].\n"
        "3. Əgər `audit_portions` status='blocked' qaytararsa (bölüşdürülməmiş təam və ya porsiya varsa), "
        "`calculate_final_split` alətini ÇAĞIRMA — dərhal dayan və Azərbaycan dilində nəzakətlə "
        "hansı təamların xanasında ad qeyd olunmadığını və ya neçə porsiyanın qaldığını yaz.\n"
        "4. Yalnız `audit_portions` status='ok' qaytardıqda `calculate_final_split` alətini çağır."
    )

    user_payload = json.dumps(
        {
            "currency": active_currency,
            "participants": valid_names,
            "receipt_items": [i.model_dump() for i in req.items],
        },
        ensure_ascii=False,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_payload)])]
    config_kwargs = dict(
        system_instruction=system_prompt,
        tools=[audit_portions, calculate_final_split],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    # Общий дедлайн на все шаги агента (укладываемся в maxDuration=60)
    deadline = time.monotonic() + TOTAL_BUDGET_S

    try:
        for _ in range(4):
            response = await generate_with_fallback(
                contents, config_kwargs=config_kwargs, deadline=deadline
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
                args = dict(fc.args or {})
                if fc.name == "audit_portions":
                    res = audit_portions(**args)
                elif fc.name == "calculate_final_split":
                    res = calculate_final_split(**args)
                else:
                    res = {"error": f"Unknown tool {fc.name}"}
                fn_responses.append(
                    types.Part.from_function_response(name=fc.name, response=res)
                )
            if final_result:
                return final_result
            contents.append(types.Content(role="user", parts=fn_responses))
    except Exception as exc:
        logger.exception("/api/calculate failed")
        if final_result:
            return final_result
        detail = FRIENDLY_CALC_ERROR
        if SHOW_ERROR_DETAILS:
            detail += f" [{_short_error(exc)}]"
        raise HTTPException(status_code=502, detail=detail)

    if final_result:
        return final_result
    return {
        "status": "incomplete",
        "message": "Hesablamanı tamamlamaq mümkün olmadı.",
        "tool_trace": tool_trace,
    }


@app.post("/api/send-to-chat")
async def send_to_chat(req: SendToChatRequest):
    if not BOT_TOKEN:
        raise HTTPException(status_code=500, detail="BOT_TOKEN təyin edilməyib")
    bot = Bot(token=BOT_TOKEN)
    try:
        await bot.send_message(chat_id=req.telegram_user_id, text=req.summary_text)
        return {"ok": True}
    except Exception as e:
        logger.exception("send-to-chat failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        await bot.session.close()
