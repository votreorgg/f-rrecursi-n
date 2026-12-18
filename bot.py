import asyncio
import html
import io
import os
import re
import time
from collections import defaultdict
from typing import Any

import docx
from aiogram import Bot, Dispatcher, F, types
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BufferedInputFile, KeyboardButton, ReplyKeyboardMarkup
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from google.genai.errors import APIError, ServerError
from PIL import Image
from pypdf import PdfReader

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not BOT_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("Не заданы BOT_TOKEN или GEMINI_API_KEY")

bot = Bot(
    token=BOT_TOKEN,
    default=DefaultBotProperties(parse_mode=ParseMode.HTML),
)
dp = Dispatcher(storage=MemoryStorage())
client = genai.Client(api_key=GEMINI_API_KEY)

SMART_MODEL = os.getenv("GEMINI_SMART_MODEL", "gemini-3.5-flash-lite")
OCR_MODEL = os.getenv("GEMINI_OCR_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "65536"))
THINKING_BUDGET_RAW = os.getenv("GEMINI_THINKING_BUDGET", "").strip()
DEFAULT_THINKING_BUDGET: int | None = (
    int(THINKING_BUDGET_RAW) if THINKING_BUDGET_RAW.isdigit() else None
)

MEDIA_GROUP_BUFFERS: dict[str, list[tuple[types.Message, bytes]]] = defaultdict(list)
MEDIA_GROUP_LOCKS: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
USER_STATE_LOCKS: dict[tuple[int, int], asyncio.Lock] = defaultdict(asyncio.Lock)

WELCOME_TEXT = (
    "🎍🪬 привет. мой создатель уебище, приходится когда ему плохо работать за него. "
    "кидай лекцию, ченить придумаем"
)

SYSTEM_INSTRUCTION = (
    "Ты — сверхточный академический редактор, палеограф почерка и методист. "
    "Не выдумывай факты, которых нет в исходнике. "
    "Бережно сохраняй термины, даты, формулы, схемы, причинно-следственные связи и логику. "
    "Если в исходнике есть пометки [?], не додумывай их как доказанный факт. "
    "Пиши чётко, структурно, без воды, на русском языке."
)


class NoteFlow(StatesGroup):
    collecting = State()
    editing = State()


def collecting_keyboard(count: int = 0) -> ReplyKeyboardMarkup:
    label = f"Делай ({count})" if count > 0 else "Делай"
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=label), KeyboardButton(text="Сброс")],
        ],
        resize_keyboard=True,
        input_field_placeholder="Кидай фото/файлы или жми «Делай»...",
    )


def editing_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Чуть больше"), KeyboardButton(text="Чуть меньше")],
            [KeyboardButton(text="Подробнее"), KeyboardButton(text="Меньше")],
            [KeyboardButton(text="Сделано"), KeyboardButton(text="Сброс")],
        ],
        resize_keyboard=True,
        input_field_placeholder="Правка, свой запрос или «Сделано»...",
    )


def clean_markdown_line(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"__(.*?)__", r"\1", line)
    line = re.sub(r"`(.*?)`", r"\1", line)
    line = re.sub(r"^\s*#{1,6}\s*", "", line)
    return line.strip()


def format_plain_preview(text: str, limit: int = 3600) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            lines.append("")
            continue
        if re.match(r"^#{1,6}\s+", s):
            heading = clean_markdown_line(s)
            lines.append(f"\n— {heading} —")
        elif re.match(r"^[-*•]\s+", s):
            body = clean_markdown_line(re.sub(r"^[-*•]\s+", "", s))
            lines.append(f"• {body}")
        else:
            lines.append(clean_markdown_line(s))

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "\n\n…полный текст в прикреплённом .docx"


def create_docx_bytes(text: str, title: str = "Конспект") -> bytes:
    doc = docx.Document()
    doc.add_heading(title, level=1)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#### "):
            doc.add_heading(clean_markdown_line(line[5:]), level=3)
        elif line.startswith("### "):
            doc.add_heading(clean_markdown_line(line[4:]), level=3)
        elif line.startswith("## "):
            doc.add_heading(clean_markdown_line(line[3:]), level=2)
        elif line.startswith("# "):
            doc.add_heading(clean_markdown_line(line[2:]), level=1)
        elif line.startswith(("- ", "* ", "• ")):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(clean_markdown_line(line[2:]))
        else:
            doc.add_paragraph(clean_markdown_line(line))
    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio.read()


def make_bar(percent: int, width: int = 12) -> str:
    clamped = max(0, min(100, percent))
    filled = round((clamped / 100) * width)
    return "█" * filled + "░" * (width - filled)


class ProgressTracker:
    def __init__(self, message: types.Message):
        self.message = message
        self.status_msg: types.Message | None = None
        self.last_edit_ts = 0.0
        self.last_text = ""

    async def start(self, stage: str, percent: int, detail: str = ""):
        text = self._format(stage, percent, detail)
        self.status_msg = await self.message.answer(text, parse_mode=ParseMode.HTML)
        self.last_text = text
        self.last_edit_ts = time.monotonic()

    async def update(self, stage: str, percent: int, detail: str = "", force: bool = False):
        if not self.status_msg:
            await self.start(stage, percent, detail)
            return
        now = time.monotonic()
        if not force and (now - self.last_edit_ts) < 1.1:
            return
        text = self._format(stage, percent, detail)
        if text == self.last_text:
            return
        try:
            await self.status_msg.edit_text(text, parse_mode=ParseMode.HTML)
            self.last_text = text
            self.last_edit_ts = time.monotonic()
        except TelegramRetryAfter as e:
            await asyncio.sleep(min(e.retry_after, 5))
        except Exception:
            pass

    async def finish(self):
        if self.status_msg:
            try:
                await self.status_msg.delete()
            except Exception:
                pass
            self.status_msg = None

    @staticmethod
    def _format(stage: str, percent: int, detail: str) -> str:
        bar = make_bar(percent)
        safe_stage = html.escape(stage)
        safe_detail = html.escape(detail)
        extra = f"\n{safe_detail}" if safe_detail else ""
        return f"⚙️ <b>{safe_stage}</b>\n<code>[{bar}]</code> <b>{percent}%</b>{extra}"


def extract_text_from_file(file_bytes: bytes, file_name: str) -> str:
    ext = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
    if ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == "docx":
        document = docx.Document(io.BytesIO(file_bytes))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    parts.append(row_text)
        return "\n".join(parts)
    return ""


async def append_items_to_state(
    state: FSMContext,
    chat_id: int,
    user_id: int,
    new_items: list[dict[str, Any]],
) -> int:
    lock = USER_STATE_LOCKS[(chat_id, user_id)]
    async with lock:
        data = await state.get_data()
        items: list[dict[str, Any]] = list(data.get("items", []))
        items.extend(new_items)
        await state.set_state(NoteFlow.collecting)
        await state.update_data(items=items)
        return len(items)


def compute_detail_budget(original_text: str, current_summary: str) -> tuple[int, int]:
    orig_len = len(original_text.strip())
    curr_len = len(current_summary.strip())
    if orig_len <= 0:
        return max(curr_len + 300, 800), max(curr_len + 600, 1500)

    hard_cap = orig_len
    if orig_len < 600:
        target = hard_cap
    else:
        target = int(orig_len * 0.92)
        if curr_len > 0 and target <= curr_len:
            target = min(
                hard_cap,
                max(curr_len + int((hard_cap - curr_len) * 0.65), int(orig_len * 0.96)),
            )
    return target, hard_cap


def hard_trim_to_cap(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    for sep in ("\n\n", "\n", ". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx >= int(max_chars * 0.7):
            return cut[: idx + (len(sep) if sep.strip() else 0)].strip()
    return cut.strip()


async def gemini_generate(
    model: str,
    contents: Any,
    temperature: float = 0.2,
    thinking_budget: int | None = DEFAULT_THINKING_BUDGET,
    max_output_tokens: int | None = MAX_OUTPUT_TOKENS,
) -> str:
    models_to_try = [model]
    if FALLBACK_MODEL and FALLBACK_MODEL not in models_to_try:
        models_to_try.append(FALLBACK_MODEL)

    last_err: Exception | None = None
    for current_model in models_to_try:
        for attempt in range(4):
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": SYSTEM_INSTRUCTION,
                "temperature": temperature,
            }
            if thinking_budget is not None:
                cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                    thinking_budget=thinking_budget
                )
            if max_output_tokens is not None:
                cfg_kwargs["max_output_tokens"] = max_output_tokens
            config = genai_types.GenerateContentConfig(**cfg_kwargs)

            def _call() -> str:
                resp = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                return (resp.text or "").strip()

            try:
                return await asyncio.to_thread(_call)
            except (ServerError, APIError) as e:
                last_err = e
                msg = str(e)
                if (
                    "503" in msg
                    or "UNAVAILABLE" in msg
                    or "429" in msg
                    or "RESOURCE_EXHAUSTED" in msg
                ):
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
                raise
            except Exception as e:
                last_err = e
                await asyncio.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Gemini не ответил после ретраев: {last_err}")


async def enforce_length_cap(
    text: str,
    max_chars: int,
    min_detail_target: int | None = None,
    floor_chars: int = 0,
) -> str:
    clean_text = text.strip()
    if max_chars <= 0 or len(clean_text) <= max_chars:
        return clean_text

    compress_prompt = (
        f"Сожми следующий конспект так, чтобы его длина была строго НЕ БОЛЬШЕ {max_chars} символов "
        "(включая пробелы и переносы строк), но сохрани максимум деталей, терминов, дат и связей. "
        "Не добавляй вступлений от себя и не обрывай текст на полуслове.\n\n"
        f"ТЕКСТ:\n{clean_text}"
    )
    try:
        compressed = await gemini_generate(
            SMART_MODEL,
            compress_prompt,
            temperature=0.15,
            thinking_budget=None,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        compressed = compressed.strip()
        if compressed and len(compressed) <= max_chars:
            if floor_chars > 0 and len(compressed) < floor_chars:
                return hard_trim_to_cap(clean_text, max_chars)
            if min_detail_target is None or len(compressed) >= min(
                max_chars, int(min_detail_target * 0.55)
            ):
                return compressed
    except Exception:
        pass

    return hard_trim_to_cap(clean_text, max_chars)


async def send_docx_result(
    message: types.Message,
    text: str,
    version: int,
    is_final: bool = False,
):
    doc_bytes = create_docx_bytes(text, title=f"Конспект (v{version})")
    file = BufferedInputFile(doc_bytes, filename=f"konspekt_v{version}.docx")

    preview = format_plain_preview(text)
    kb = collecting_keyboard(0) if is_final else editing_keyboard()

    await message.answer(preview, parse_mode=None, reply_markup=kb)
    await message.answer_document(
        file,
        caption=f"konspekt_v{version}.docx",
        parse_mode=None,
        reply_markup=kb,
    )


async def _heartbeat_typing(chat_id: int, stop_event: asyncio.Event):
    while not stop_event.is_set():
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=4.0)
        except asyncio.TimeoutError:
            continue


async def build_merged_summary(
    message: types.Message,
    state: FSMContext,
    items: list[dict[str, Any]],
):
    tracker = ProgressTracker(message)
    await tracker.start("Старт сборки", 5, f"Материалов в очереди: {len(items)}")

    stop_typing = asyncio.Event()
    typing_task = asyncio.create_task(_heartbeat_typing(message.chat.id, stop_typing))

    ocr_sections: list[str] = []
    total = len(items)

    try:
        for idx, item in enumerate(items, start=1):
            base_pct = 10 + int(((idx - 1) / max(total, 1)) * 50)
            if item["kind"] == "photo":
                await tracker.update(
                    "Распознаю почерк и фото",
                    base_pct,
                    f"Страница {idx} из {total}",
                    force=True,
                )
                image = Image.open(io.BytesIO(item["bytes"]))
                ocr_prompt = (
                    f"Это страница/фрагмент №{idx} из {total} лекции. "
                    "Перепиши весь текст максимально точно, включая почерк, стрелки, сокращения, "
                    "таблицы и формулы. Нечитаемые куски пометь как [?]."
                )
                text = await gemini_generate(
                    OCR_MODEL,
                    [image, ocr_prompt],
                    temperature=0.1,
                    thinking_budget=None,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                )
                ocr_sections.append(f"--- ФРАГМЕНТ {idx} (ФОТО) ---\n{text}")
            else:
                await tracker.update(
                    "Обрабатываю файл",
                    base_pct,
                    f"Документ {idx}/{total}: {item.get('name', 'file')}",
                    force=True,
                )
                raw = item["text"]
                if len(raw) > 60000:
                    raw = await gemini_generate(
                        OCR_MODEL,
                        "Сожми без потери фактов, терминов, дат и формул:\n\n" + raw[:120000],
                        temperature=0.15,
                        thinking_budget=None,
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                    )
                ocr_sections.append(
                    f"--- ФРАГМЕНТ {idx} (ФАЙЛ: {item.get('name', 'file')}) ---\n{raw}"
                )

        merged_source = "\n\n".join(ocr_sections)[:150000]

        await tracker.update(
            "Синтезирую единый конспект",
            75,
            "Объединяю фрагменты, убираю дубли, строю структуру",
            force=True,
        )

        synthesis_prompt = (
            "Перед тобой распознанные фрагменты одной лекции (фото почерка и/или файлы). "
            "Объедини их в ЕДИНЫЙ, связный, глубокий и структурированный конспект на русском языке.\n"
            "Требования:\n"
            "- Устрани повторы между страницами, но не теряй уникальные детали.\n"
            "- Выстрой иерархию разделов и подразделов.\n"
            "- Отдельно выдели ключевые термины, формулы, даты и выводы.\n"
            "- Если в фрагментах есть [?], добавь краткий блок «Спорные места для проверки».\n\n"
            f"МАТЕРИАЛЫ:\n{merged_source}"
        )
        summary = await gemini_generate(
            SMART_MODEL,
            synthesis_prompt,
            temperature=0.2,
            thinking_budget=DEFAULT_THINKING_BUDGET,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

        await tracker.update("Упаковываю в .docx", 95, "Формирую файл v1", force=True)

        await state.set_state(NoteFlow.editing)
        await state.update_data(
            items=[],
            original_text=merged_source,
            last_summary=summary,
            edits=[],
            version=1,
        )

        await tracker.finish()
        await send_docx_result(message, summary, version=1, is_final=False)
    except Exception as e:
        await tracker.finish()
        await message.answer(
            f"Не удалось собрать конспект (возможно, сервер Gemini перегружен). Попробуй ещё раз.\nДетали: {e}",
            parse_mode=None,
            reply_markup=collecting_keyboard(len(items)),
        )
    finally:
        stop_typing.set()
        await typing_task


async def _flush_media_group(
    media_group_id: str,
    chat_id: int,
    user_id: int,
    state: FSMContext,
):
    await asyncio.sleep(1.2)
    lock = MEDIA_GROUP_LOCKS[media_group_id]
    async with lock:
        entries = MEDIA_GROUP_BUFFERS.pop(media_group_id, [])
        MEDIA_GROUP_LOCKS.pop(media_group_id, None)

    if not entries:
        return

    entries.sort(key=lambda pair: pair[0].message_id)
    last_msg = entries[-1][0]
    new_items = [{"kind": "photo", "bytes": raw_bytes} for _, raw_bytes in entries]

    total_count = await append_items_to_state(state, chat_id, user_id, new_items)
    await last_msg.answer(
        f"Добавил альбом из {len(new_items)} фото (всего в очереди: {total_count}). Кидай ещё или жми «Делай».",
        parse_mode=None,
        reply_markup=collecting_keyboard(total_count),
    )


@dp.message(CommandStart())
async def cmd_start(message: types.Message, state: FSMContext):
    user_id = message.from_user.id if message.from_user else message.chat.id
    async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
        await state.clear()
        await state.set_state(NoteFlow.collecting)
        await state.update_data(items=[])
    await message.answer(WELCOME_TEXT, parse_mode=None, reply_markup=collecting_keyboard(0))


@dp.message(F.text.casefold() == "сброс")
async def cmd_reset(message: types.Message, state: FSMContext):
    user_id = message.from_user.id if message.from_user else message.chat.id
    async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
        await state.clear()
        await state.set_state(NoteFlow.collecting)
        await state.update_data(items=[])
    await message.answer(
        "Ок, всё сбросил. Кидай новые фото или файлы, потом жми «Делай».",
        parse_mode=None,
        reply_markup=collecting_keyboard(0),
    )


@dp.message(F.text.casefold() == "сделано")
async def cmd_done(message: types.Message, state: FSMContext):
    user_id = message.from_user.id if message.from_user else message.chat.id
    async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
        await state.clear()
        await state.set_state(NoteFlow.collecting)
        await state.update_data(items=[])
    await message.answer(
        "Принято, конспект закрыт. Готов к новому сокращению — кидай фото или файлы.",
        parse_mode=None,
        reply_markup=collecting_keyboard(0),
    )


@dp.message(F.photo)
async def handle_photo(message: types.Message, state: FSMContext):
    photo = message.photo[-1]
    buf = io.BytesIO()
    await bot.download(photo, destination=buf)
    raw_bytes = buf.getvalue()

    user_id = message.from_user.id if message.from_user else message.chat.id
    if message.media_group_id:
        mg_id = message.media_group_id
        lock = MEDIA_GROUP_LOCKS[mg_id]
        async with lock:
            is_first = mg_id not in MEDIA_GROUP_BUFFERS
            MEDIA_GROUP_BUFFERS[mg_id].append((message, raw_bytes))
        if is_first:
            asyncio.create_task(_flush_media_group(mg_id, message.chat.id, user_id, state))
        return

    total_count = await append_items_to_state(
        state,
        message.chat.id,
        user_id,
        [{"kind": "photo", "bytes": raw_bytes}],
    )
    await message.answer(
        f"Добавил фото #{total_count}. Кидай ещё или жми «Делай».",
        parse_mode=None,
        reply_markup=collecting_keyboard(total_count),
    )


@dp.message(F.document)
async def handle_document(message: types.Message, state: FSMContext):
    doc = message.document
    if not doc or not doc.file_name:
        return

    user_id = message.from_user.id if message.from_user else message.chat.id
    lower_name = doc.file_name.lower()

    if lower_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        buf = io.BytesIO()
        await bot.download(doc, destination=buf)
        total_count = await append_items_to_state(
            state,
            message.chat.id,
            user_id,
            [{"kind": "photo", "bytes": buf.getvalue()}],
        )
        await message.answer(
            f"Добавил изображение #{total_count} ({doc.file_name}). Жми «Делай» когда хватит.",
            parse_mode=None,
            reply_markup=collecting_keyboard(total_count),
        )
        return

    if not lower_name.endswith((".pdf", ".docx", ".txt")):
        await message.answer("Поддерживаю фото и файлы PDF, DOCX, TXT.", parse_mode=None)
        return

    buf = io.BytesIO()
    await bot.download(doc, destination=buf)
    extracted = extract_text_from_file(buf.getvalue(), doc.file_name)
    if not extracted.strip():
        await message.answer(
            f"В «{doc.file_name}» не удалось достать текст (возможно, скан). Кинь страницы фото.",
            parse_mode=None,
        )
        return

    total_count = await append_items_to_state(
        state,
        message.chat.id,
        user_id,
        [{"kind": "doc", "name": doc.file_name, "text": extracted}],
    )
    await message.answer(
        f"Добавил файл «{doc.file_name}» (в очереди материалов: {total_count}). Жми «Делай».",
        parse_mode=None,
        reply_markup=collecting_keyboard(total_count),
    )


@dp.message(F.text)
async def handle_text(message: types.Message, state: FSMContext):
    raw = (message.text or "").strip()
    lower = raw.lower()
    user_id = message.from_user.id if message.from_user else message.chat.id

    async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
        current_state = await state.get_state()
        data = await state.get_data()

    if lower == "делай" or lower.startswith("делай "):
        items: list[dict[str, Any]] = list(data.get("items", []))
        if not items:
            await message.answer(
                "Очередь пуста. Сначала скинь фото или файлы.",
                parse_mode=None,
                reply_markup=collecting_keyboard(0),
            )
            return
        await build_merged_summary(message, state, items)
        return

    if current_state != NoteFlow.editing.state:
        async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
            await state.set_state(NoteFlow.collecting)
        await message.answer(
            "Сначала скинь фото/файлы конспекта, а потом нажми «Делай».",
            parse_mode=None,
            reply_markup=collecting_keyboard(0),
        )
        return

    original_text = data.get("original_text", "")
    last_summary = data.get("last_summary", "")
    edits: list[str] = list(data.get("edits", []))
    version = int(data.get("version", 1)) + 1

    target_chars, hard_cap = compute_detail_budget(original_text, last_summary)
    is_more_detailed = lower == "подробнее"

    if lower == "чуть больше":
        rule = (
            "Увеличь объём примерно на 25–35%, дотянув важные детали, примеры и пояснения из исходника. "
            f"Строго не превышай {hard_cap} символов исходника."
        )
    elif lower == "чуть меньше":
        rule = "Сократи объём примерно на 25–35%, убрав второстепенные формулировки без потери фактов."
    elif is_more_detailed:
        rule = (
            "Сделай ЗНАЧИТЕЛЬНО более подробный и глубокий конспект по сравнению с текущей версией: "
            "восстанови пропущенные аргументы, причинно-следственные связи, нюансы, определения, "
            "контекст и формулировки из исходника, разбей на чёткие разделы и подпункты. "
            f"Целевой объём — около {target_chars} символов, но ЖЁСТКО НЕ ПРЕВЫШАЙ {hard_cap} символов "
            "(объём итогового текста не может быть больше объёма исходника)."
        )
    elif lower == "меньше":
        rule = "Оставь жёсткий скелет: ключевые тезисы, формулы и определения списком."
    else:
        rule = (
            f"Примени пользовательскую правку: {raw}. "
            f"Не превышай объём исходника ({hard_cap} символов)."
        )

    tracker = ProgressTracker(message)
    await tracker.start("Применяю правку", 20, raw)

    stop_typing = asyncio.Event()
    typing_task = asyncio.create_task(_heartbeat_typing(message.chat.id, stop_typing))

    try:
        await tracker.update(
            "Пересчитываю структуру",
            55,
            "Сверяю с исходником и лимитом объёма",
            force=True,
        )
        history_str = "\n".join(f"- {e}" for e in edits[-8:]) or "нет"
        prompt = (
            f"ИСХОДНИК (длина {len(original_text)} симв.):\n{original_text}\n\n"
            f"ТЕКУЩАЯ ВЕРСИЯ (v{version - 1}, длина {len(last_summary)} симв.):\n{last_summary}\n\n"
            f"ПРЕДЫДУЩИЕ ПРАВКИ:\n{history_str}\n\n"
            f"НОВАЯ ЗАДАЧА: {rule}"
        )

        new_summary = await gemini_generate(
            SMART_MODEL,
            prompt,
            temperature=0.2,
            thinking_budget=DEFAULT_THINKING_BUDGET,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

        if len(original_text.strip()) > 0:
            await tracker.update(
                "Проверяю лимит объёма",
                82,
                f"Потолок: {hard_cap} симв.",
                force=True,
            )
            floor_chars = len(last_summary) if is_more_detailed else 0
            new_summary = await enforce_length_cap(
                new_summary,
                max_chars=hard_cap,
                min_detail_target=target_chars if is_more_detailed else None,
                floor_chars=floor_chars,
            )

        await tracker.update("Обновляю .docx", 94, f"Собираю версию v{version}", force=True)
        edits.append(raw)
        async with USER_STATE_LOCKS[(message.chat.id, user_id)]:
            await state.update_data(last_summary=new_summary, edits=edits, version=version)

        await tracker.finish()
        await send_docx_result(message, new_summary, version=version, is_final=False)
    except Exception as e:
        await tracker.finish()
        await message.answer(
            f"Правка не прошла (возможно, сервер Gemini перегружен). Нажми кнопку ещё раз.\nДетали: {e}",
            parse_mode=None,
            reply_markup=editing_keyboard(),
        )
    finally:
        stop_typing.set()
        await typing_task


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
