from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = Path(__file__).parent / "all_notes.txt"
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    length_function=len,
)

chunks = splitter.split_text(text)

print(f"文档总字符数：{len(text)}")
print(f"切割段数：{len(chunks)}\n")
for i, chunk in enumerate(chunks, 1):
    preview = chunk[:50].replace("\n", " ")
    print(f"第{i:02d}段 ({len(chunk)}字)：{preview}...")