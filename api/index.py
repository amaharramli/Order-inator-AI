import asyncio, json, time
from google import genai
from google.genai import types, errors
from pydantic import BaseModel

# Порядок: основная -> самая быстрая -> резервная
MODEL_CHAIN = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"]
PER_ATTEMPT_MS = 20_000      # минимум для API — 10 000
TOTAL_BUDGET_S = 50          # при maxDuration=60
FALLBACK_CODES = {404, 429, 500, 502, 503, 504}

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class ReceiptItem(BaseModel):
    id: int
    name: str
    quantity: int
    unit_price: float

class Receipt(BaseModel):
    items: list[ReceiptItem]
    service_fee_percent: float = 0
    currency: str = "AZN"

def _thinking_variants():
    """Сначала минимальный thinking, потом без настройки — на случай, если SDK/модель не принимает параметр."""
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

async def generate_with_fallback(contents, *, system_instruction=None,
                                 response_schema=None, tools=None, models=MODEL_CHAIN):
    start = time.monotonic()
    last_err = None
    for model in models:
        for thinking in _thinking_variants():
            remaining = TOTAL_BUDGET_S - (time.monotonic() - start)
            if remaining < 10:
                raise TimeoutError("Vaxt limiti bitdi") from last_err
            timeout_ms = int(min(PER_ATTEMPT_MS, remaining * 1000))
            cfg = dict(
                http_options=types.HttpOptions(timeout=timeout_ms),
                temperature=0,
            )
            if system_instruction: cfg["system_instruction"] = system_instruction
            if thinking: cfg["thinking_config"] = thinking
            if response_schema:
                cfg["response_mime_type"] = "application/json"
                cfg["response_schema"] = response_schema
            if tools: cfg["tools"] = tools
            try:
                return await client.aio.models.generate_content(
                    model=model, contents=contents,
                    config=types.GenerateContentConfig(**cfg))
            except errors.APIError as e:
                last_err = e
                msg = str(e).lower()
                if e.code == 400 and "think" in msg:
                    continue            # тот же model, следующий вариант thinking
                if e.code in FALLBACK_CODES:
                    break               # к следующей модели
                raise                   # реальная ошибка (ключ, запрос) — не маскируем
            except (asyncio.TimeoutError, TimeoutError) as e:
                last_err = e
                break
    raise last_err or RuntimeError("Gemini cavab vermədi")

CURRENCY_MAP = {"₽": "RUB", "$": "USD", "€": "EUR", "₼": "AZN", "₺": "TRY",
                "RUB": "RUB", "USD": "USD", "EUR": "EUR", "TRY": "TRY", "AZN": "AZN"}

def normalize_currency(c: str | None) -> str:
    return CURRENCY_MAP.get((c or "").strip().upper(), CURRENCY_MAP.get((c or "").strip(), "AZN"))

PARSE_PROMPT = """Bu restoran çekidir. JSON qaytar: items (id 1-dən başlayaraq, name, quantity, unit_price),
service_fee_percent, currency.
Qaydalar:
- Cəmi, Subtotal, Vergi, Servis, Всего, Итого sətirlərini items-ə daxil etmə. Servis/ƏDV faizi varsa service_fee_percent-ə yaz, yoxdursa 0.
- Çekdə sütun "Сумма/Məbləğ" sətir üzrə CƏMİ məbləği göstərir. unit_price = sətir məbləği / quantity (1 porsiyanın qiyməti).
  Məsələn "Düyü 4x20.00" -> quantity=4, unit_price=5.00.
- currency: çekdə valyuta (RUB, USD, EUR, TRY, AZN, ₽, $, €, ₼) göstərilibsə ISO kodunu yaz. Heç bir valyuta yoxdursa "AZN".
- Adları çekdəki kimi saxla. Rəqəmləri dəqiq oxu."""

async def parse_receipt(image_bytes: bytes, mime: str = "image/jpeg") -> dict:
    resp = await generate_with_fallback(
        [types.Part.from_bytes(data=image_bytes, mime_type=mime), PARSE_PROMPT],
        response_schema=Receipt,
    )
    data = resp.parsed.model_dump() if getattr(resp, "parsed", None) else json.loads(resp.text)
    data["currency"] = normalize_currency(data.get("currency"))
    return data
