import asyncio
import io
import os
import re
import time
from typing import Any

import docx
from aiogram import Bot, Dispatcher, F, types
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BufferedInputFile, KeyboardButton, ReplyKeyboardMarkup
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from PIL import Image
from pypdf import PdfReader

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not BOT_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("Не заданы BOT_TOKEN или GEMINI_API_KEY")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher(storage=MemoryStorage())
client = genai.Client(api_key=GEMINI_API_KEY)

SMART_MODEL = os.getenv("GEMINI_SMART_MODEL", "gemini-3.5-flash-lite")
OCR_MODEL = os.getenv("GEMINI_OCR_MODEL", "gemini-3.5-flash-lite")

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


def strip_md(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"__(.*?)__", r"\1", line)
    line = re.sub(r"`(.*?)`", r"\1", line)
    return line.strip()


def create_docx_bytes(text: str, title: str = "Конспект") -> bytes:
    doc = docx.Document()
    doc.add_heading(title, level=1)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#### "):
            doc.add_heading(strip_md(line[5:]), level=3)
        elif line.startswith("### "):
            doc.add_heading(strip_md(line[4:]), level=3)
        elif line.startswith("## "):
            doc.add_heading(strip_md(line[3:]), level=2)
        elif line.startswith("# "):
            doc.add_heading(strip_md(line[2:]), level=1)
        elif line.startswith(("- ", "* ", "• ")):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(strip_md(line[2:]))
        else:
            doc.add_paragraph(strip_md(line))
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
        self.status_msg = await self.message.answer(text)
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
            await self.status_msg.edit_text(text)
            self.last_text = text
            self.last_edit_ts = time.monotonic()
        except TelegramRetryAfter as e:
            await asyncio.sleep(min(e.retry_after, 5))
        except Exception:
            pass

    async def finish(self, summary: str = "Готово"):
        if self.status_msg:
            try:
                await self.status_msg.delete()
            except Exception:
                pass
            self.status_msg = None

    @staticmethod
    def _format(stage: str, percent: int, detail: str) -> str:
        bar = make_bar(percent)
        extra = f"\n{detail}" if detail else ""
        return f"⚙️ <b>{stage}</b>\n<code>[{bar}]</code> <b>{percent}%</b>{extra}"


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


async def gemini_generate(
    model: str,
    contents: Any,
    temperature: float = 0.2,
    thinking_budget: int | None = None,
) -> str:
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "temperature": temperature,
    }
    if thinking_budget is not None:
        cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    config = genai_types.GenerateContentConfig(**cfg_kwargs)

    def _call() -> str:
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        return (resp.text or "").strip()

    return await asyncio.to_thread(_call)


async def send_docx_result(message: types.Message, text: str, version: int, is_final: bool = False):
    doc_bytes = create_docx_bytes(text, title=f"Конспект (v{version})")
    file = BufferedInputFile(doc_bytes, filename=f"konspekt_v{version}.docx")

    preview = text if len(text) <= 3800 else text[:3800] + "\n\n…полный текст в прикреплённом .docx"
    kb = collecting_keyboard(0) if is_final else editing_keyboard()

    await message.answer(preview, reply_markup=kb)
    await message.answer_document(
        file,
        caption=f"📄 konspekt_v{version}.docx",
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


async def build_merged_summary(message: types.Message, state: FSMContext, items: list[dict[str, Any]]):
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
                text = await gemini_generate(OCR_MODEL, [image, ocr_prompt], temperature=0.1)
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
            thinking_budget=2048,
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
    finally:
        stop_typing.set()
        await typing_task


@dp.message(CommandStart())
async def cmd_start(message: types.Message, state: FSMContext):
    await state.clear()
    await state.set_state(NoteFlow.collecting)
    await state.update_data(items=[])
    await message.answer(WELCOME_TEXT, reply_markup=collecting_keyboard(0))


@dp.message(F.text.casefold() == "сброс")
async def cmd_reset(message: types.Message, state: FSMContext):
    await state.clear()
    await state.set_state(NoteFlow.collecting)
    await state.update_data(items=[])
    await message.answer(
        "Ок, всё сбросил. Кидай новые фото или файлы, потом жми «Делай».",
        reply_markup=collecting_keyboard(0),
    )


@dp.message(F.text.casefold() == "сделано")
async def cmd_done(message: types.Message, state: FSMContext):
    await state.clear()
    await state.set_state(NoteFlow.collecting)
    await state.update_data(items=[])
    await message.answer(
        "Принято, конспект закрыт. Готов к новому сокращению — кидай фото или файлы.",
        reply_markup=collecting_keyboard(0),
    )


@dp.message(F.photo)
async def handle_photo(message: types.Message, state: FSMContext):
    current_state = await state.get_state()
    if current_state not in (NoteFlow.collecting.state, NoteFlow.editing.state):
        await state.set_state(NoteFlow.collecting)

    data = await state.get_data()
    items: list[dict[str, Any]] = list(data.get("items", []))

    photo = message.photo[-1]
    buf = io.BytesIO()
    await bot.download(photo, destination=buf)

    items.append({"kind": "photo", "bytes": buf.getvalue()})
    await state.set_state(NoteFlow.collecting)
    await state.update_data(items=items)

    await message.answer(
        f"Добавил фото #{len(items)}. Кидай ещё или жми «Делай».",
        reply_markup=collecting_keyboard(len(items)),
    )


@dp.message(F.document)
async def handle_document(message: types.Message, state: FSMContext):
    doc = message.document
    if not doc or not doc.file_name:
        return

    lower_name = doc.file_name.lower()
    if lower_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        buf = io.BytesIO()
        await bot.download(doc, destination=buf)
        data = await state.get_data()
        items = list(data.get("items", []))
        items.append({"kind": "photo", "bytes": buf.getvalue()})
        await state.set_state(NoteFlow.collecting)
        await state.update_data(items=items)
        await message.answer(
            f"Добавил изображение #{len(items)} ({doc.file_name}). Жми «Делай» когда хватит.",
            reply_markup=collecting_keyboard(len(items)),
        )
        return

    if not lower_name.endswith((".pdf", ".docx", ".txt")):
        await message.answer("Поддерживаю фото и файлы PDF, DOCX, TXT.")
        return

    buf = io.BytesIO()
    await bot.download(doc, destination=buf)
    extracted = extract_text_from_file(buf.getvalue(), doc.file_name)
    if not extracted.strip():
        await message.answer(
            f"В «{doc.file_name}» не удалось достать текст (возможно, скан). Кинь страницы фото."
        )
        return

    data = await state.get_data()
    items = list(data.get("items", []))
    items.append({"kind": "doc", "name": doc.file_name, "text": extracted})
    await state.set_state(NoteFlow.collecting)
    await state.update_data(items=items)

    await message.answer(
        f"Добавил файл «{doc.file_name}» (в очереди материалов: {len(items)}). Жми «Делай».",
        reply_markup=collecting_keyboard(len(items)),
    )


@dp.message(F.text)
async def handle_text(message: types.Message, state: FSMContext):
    raw = (message.text or "").strip()
    lower = raw.lower()
    current_state = await state.get_state()

    # Поддержка кнопки "Делай (N)" и слова "делай"
    if lower == "делай" or lower.startswith("делай "):
        data = await state.get_data()
        items: list[dict[str, Any]] = list(data.get("items", []))
        if not items:
            await message.answer(
                "Очередь пуста. Сначала скинь фото или файлы.",
                reply_markup=collecting_keyboard(0),
            )
            return
        await build_merged_summary(message, state, items)
        return

    if current_state != NoteFlow.editing.state:
        await state.set_state(NoteFlow.collecting)
        await message.answer(
            "Сначала скинь фото/файлы конспекта, а потом нажми «Делай».",
            reply_markup=collecting_keyboard(0),
        )
        return

    data = await state.get_data()
    original_text = data.get("original_text", "")
    last_summary = data.get("last_summary", "")
    edits: list[str] = list(data.get("edits", []))
    version = int(data.get("version", 1)) + 1

    if lower == "чуть больше":
        rule = "Увеличь объём примерно на 25–35%, дотянув важные детали, примеры и пояснения из исходника."
    elif lower == "чуть меньше":
        rule = "Сократи объём примерно на 25–35%, убрав второстепенные формулировки без потери фактов."
    elif lower == "подробнее":
        rule = "Сделай максимально подробный и развёрнутый конспект с логикой, определениями и нюансами из исходника."
    elif lower == "меньше":
        rule = "Оставь жёсткий скелет: ключевые тезисы, формулы и определения списком."
    else:
        rule = f"Примени пользовательскую правку: {raw}"

    tracker = ProgressTracker(message)
    await tracker.start("Применяю правку", 20, raw)

    stop_typing = asyncio.Event()
    typing_task = asyncio.create_task(_heartbeat_typing(message.chat.id, stop_typing))

    try:
        await tracker.update("Пересчитываю структуру", 55, "Сверяю с исходником и историей правок", force=True)
        history_str = "\n".join(f"- {e}" for e in edits[-8:]) or "нет"
        prompt = (
            f"ИСХОДНИК:\n{original_text}\n\n"
            f"ТЕКУЩАЯ ВЕРСИЯ (v{version - 1}):\n{last_summary}\n\n"
            f"ПРЕДЫДУЩИЕ ПРАВКИ:\n{history_str}\n\n"
            f"НОВАЯ ЗАДАЧА: {rule}"
        )
        new_summary = await gemini_generate(
            SMART_MODEL,
            prompt,
            temperature=0.2,
            thinking_budget=2048,
        )

        await tracker.update("Обновляю .docx", 90, f"Собираю версию v{version}", force=True)
        edits.append(raw)
        await state.update_data(last_summary=new_summary, edits=edits, version=version)

        await tracker.finish()
        await send_docx_result(message, new_summary, version=version, is_final=False)
    finally:
        stop_typing.set()
        await typing_task


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
