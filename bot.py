import asyncio
import io
import os
import re
from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from aiogram.types import BufferedInputFile, ReplyKeyboardMarkup, KeyboardButton
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage

from google import genai
from google.genai import types as genai_types
from PIL import Image
from pypdf import PdfReader
import docx

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not BOT_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("Не заданы BOT_TOKEN или GEMINI_API_KEY")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher(storage=MemoryStorage())
client = genai.Client(api_key=GEMINI_API_KEY)

# Для «очень умного» режима: сильная модель для анализа и правок
SMART_MODEL = "gemini-2.5-pro"
OCR_MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = (
    "Ты — строгий академический редактор и конспектировщик. "
    "Не выдумывай факты, которых нет в исходнике. "
    "Сохраняй термины, даты, формулы, причинно-следственные связи и структуру. "
    "Пиши чётко, без воды."
)


class NoteState(StatesGroup):
    editing = State()


def get_edit_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Чуть больше"), KeyboardButton(text="Чуть меньше")],
            [KeyboardButton(text="Подробнее"), KeyboardButton(text="Меньше")],
        ],
        resize_keyboard=True,
        input_field_placeholder="Правка или свой запрос...",
    )


def strip_md(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"`(.*?)`", r"\1", line)
    return line.strip()


def create_docx_bytes(text: str, title: str = "Конспект") -> bytes:
    doc = docx.Document()
    doc.add_heading(title, level=1)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("### "):
            doc.add_heading(strip_md(line[4:]), level=3)
        elif line.startswith("## "):
            doc.add_heading(strip_md(line[3:]), level=2)
        elif line.startswith("# "):
            doc.add_heading(strip_md(line[2:]), level=1)
        elif line.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(strip_md(line[2:]))
        else:
            doc.add_paragraph(strip_md(line))
    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio.read()


async def send_result(message: types.Message, text: str, version: int):
    doc_bytes = create_docx_bytes(text, title=f"Конспект (v{version})")
    file = BufferedInputFile(doc_bytes, filename=f"konspekt_v{version}.docx")

    preview = text if len(text) <= 3900 else text[:3900] + "\n\n…полная версия в .docx"
    await message.answer(preview, reply_markup=get_edit_keyboard())
    await message.answer_document(file, caption=f"Готово: konspekt_v{version}.docx")


def extract_text_from_file(file_bytes: bytes, file_name: str) -> str:
    ext = file_name.lower().rsplit(".", 1)[-1]
    if ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == "docx":
        document = docx.Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in document.paragraphs)
    return ""


async def gemini_generate(model: str, contents, temperature: float = 0.2) -> str:
    resp = await asyncio.to_thread(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        ),
    )
    return (resp.text or "").strip()


@dp.message(CommandStart())
async def cmd_start(message: types.Message, state: FSMContext):
    await state.clear()
    await message.answer(
        "Скинь фото конспекта (включая почерк) или файл (PDF, DOCX, TXT). "
        "Сделаю умную выжимку и пришлю .docx.\n\n"
        "После ответа жми «Чуть больше», «Чуть меньше», «Подробнее», «Меньше» "
        "или напиши свою правку — каждый раз обновлю файл."
    )


@dp.message(F.photo)
async def handle_photo(message: types.Message, state: FSMContext):
    wait_msg = await message.answer("Читаю почерк и собираю конспект...")

    photo = message.photo[-1]
    file_io = io.BytesIO()
    await bot.download(photo, destination=file_io)
    file_io.seek(0)
    image = Image.open(file_io)

    ocr_prompt = (
        "Перепиши весь текст с изображения максимально точно, включая почерк, "
        "стрелки, сокращения и формулы. Нечитаемые фрагменты пометь как [?]."
    )
    raw_text = await gemini_generate(OCR_MODEL, [image, ocr_prompt], temperature=0.1)

    if not raw_text:
        await wait_msg.edit_text("Не удалось распознать текст на фото.")
        return

    summary_prompt = (
        "Сделай структурированный конспект на русском языке по исходнику. "
        "Выдели заголовки, тезисы, определения и формулы.\n\n"
        f"ИСХОДНИК:\n{raw_text}"
    )
    summary = await gemini_generate(SMART_MODEL, summary_prompt, temperature=0.25)

    await state.set_state(NoteState.editing)
    await state.update_data(
        original_text=raw_text,
        last_summary=summary,
        edits=[],
        version=1,
    )

    await wait_msg.delete()
    await send_result(message, summary, version=1)


@dp.message(F.document)
async def handle_document(message: types.Message, state: FSMContext):
    doc = message.document
    if not doc or not doc.file_name.lower().endswith((".pdf", ".docx", ".txt")):
        await message.answer("Нужен файл PDF, DOCX или TXT.")
        return

    wait_msg = await message.answer("Разбираю файл и делаю конспект...")

    file_io = io.BytesIO()
    await bot.download(doc, destination=file_io)
    raw_text = extract_text_from_file(file_io.getvalue(), doc.file_name)

    if not raw_text.strip():
        await wait_msg.edit_text("Текст не извлечён. Если это скан — отправь как фото.")
        return

    summary_prompt = (
        "Сделай структурированный конспект на русском языке по тексту файла. "
        "Сохрани ключевые тезисы, термины и связи.\n\n"
        f"ИСХОДНИК:\n{raw_text[:120000]}"
    )
    summary = await gemini_generate(SMART_MODEL, summary_prompt, temperature=0.25)

    await state.set_state(NoteState.editing)
    await state.update_data(
        original_text=raw_text[:120000],
        last_summary=summary,
        edits=[],
        version=1,
    )

    await wait_msg.delete()
    await send_result(message, summary, version=1)


@dp.message(NoteState.editing, F.text)
async def handle_edit(message: types.Message, state: FSMContext):
    req = message.text.strip()
    data = await state.get_data()
    original_text = data.get("original_text", "")
    last_summary = data.get("last_summary", "")
    edits = data.get("edits", [])
    version = data.get("version", 1) + 1

    wait_msg = await message.answer(f"Обновляю конспект: «{req}»...")

    cmd = req.lower()
    if cmd == "чуть больше":
        rule = "Увеличь объём примерно на 25–35%, дотянув важные детали из исходника."
    elif cmd == "чуть меньше":
        rule = "Сократи объём примерно на 25–35%, убрав второстепенные пояснения."
    elif cmd == "подробнее":
        rule = "Сделай развёрнутый конспект с пояснениями, логикой и терминами из исходника."
    elif cmd == "меньше":
        rule = "Оставь только жёсткий скелет: ключевые тезисы и определения."
    else:
        rule = f"Примени правку: {req}"

    edits_history = "\n".join(f"- {e}" for e in edits[-6:])
    prompt = (
        f"ИСХОДНИК:\n{original_text}\n\n"
        f"ТЕКУЩАЯ ВЕРСИЯ:\n{last_summary}\n\n"
        f"ПРЕДЫДУЩИЕ ПРАВКИ:\n{edits_history or 'нет'}\n\n"
        f"НОВАЯ ЗАДАЧА: {rule}"
    )

    new_summary = await gemini_generate(SMART_MODEL, prompt, temperature=0.25)
    edits.append(req)

    await state.update_data(last_summary=new_summary, edits=edits, version=version)
    await wait_msg.delete()
    await send_result(message, new_summary, version=version)


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
