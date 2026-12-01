"""
generate_text_description.py
--------------------------------------------------
Generate enhanced natural language descriptions for each typhoon record
using GPT-4o, with knowledge-augmented meteorological context.

Author: Lincan Li
Date: 2025-06-02
"""

import os
import re
import json
import time
import urllib.request
import backoff
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# =====================================================
# Configuration
INPUT_CSV = "HURDAT_2new_3000.csv"
OUTPUT_CSV = INPUT_CSV.replace(".csv", "_with_descriptions.csv")
MAX_ROWS = None      # 正式跑全量（如需测试可改为数字，如 5）
MAX_WORKERS = 4      # 本地 Ollama 单卡建议设为 1，避免多并发抢占显存
SAVE_EVERY = 20      # 每完成 20 条自动保存一次，支持断点续跑

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3.5:4b"

# =====================================================
# Build Enhanced Prompt

def build_prompt(row: pd.Series) -> str:
    """
    Build a meteorologically rich GPT-4o prompt dynamically
    from one row of typhoon numerical features.
    """

    # Convert all columns in the current row into a readable "key: value" block
    record_lines = []
    for col, val in row.items():
        if col == "description" or pd.isna(val):
            continue  # skip description column and missing values
        record_lines.append(f"{col.strip()}: {val}")
    record_block = "\n".join(record_lines)

    # Knowledge-augmented prompt template
    prompt = f"""
You are a senior meteorologist and AI forecasting researcher. 
You have access to both structured typhoon records and extensive meteorological knowledge from global databases.

Your task:
Given the following structured typhoon record, generate a comprehensive, natural-language description
of the typhoon’s situation at that specific time. 

You should:
1. Describe the typhoon’s current characteristics based on the data provided (position, wind, pressure, etc.).
2. Enrich the description using your broader knowledge — include relevant context such as:
   - The general phase of the typhoon (formation, intensification, peak, weakening, or landfall),
   - Recent or upcoming trajectory changes (e.g., turning northward, approaching land, dissipating),
   - Any notable impacts or comparisons with other storms, if known.
3. If this storm is historically known (e.g., Hurricane IAN, MILTON, etc.), briefly mention a factual background 
   or effect based on reliable meteorological information.
4. Write in an informative, fluent, and factual tone suitable for a scientific meteorological report.
5. Keep the output concise: 3–6 well-structured sentences.
6. If any data values are missing, skip them gracefully.

Here is the structured typhoon record:
{record_block}

Now write the natural-language description:
"""
    return prompt.strip()


# =====================================================
# Retry Wrapper for GPT API

@backoff.on_exception(backoff.expo, Exception, max_tries=5)
def generate_description(prompt: str) -> str:
    """
    Call local Ollama (/api/chat) to generate the description for one record.
    Disables thinking mode and sets num_ctx=2048 for fast local inference.
    """
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 300,
            "temperature": 0.3,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "") or ""
    # 兜底过滤可能残留的 <think>...</think> 标签
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def process_one(idx: int, prompt: str):
    """Worker function for multi-threaded API calls."""
    try:
        desc = generate_description(prompt)
        if not desc:
            desc = "ERROR"
    except Exception as e:
        print(f"\nError on row {idx}: {e}")
        desc = "ERROR"
    return idx, desc


# =====================================================
# Main Processing Function
def main():
    # 支持断点续跑：若输出文件已存在则直接读取
    if os.path.exists(OUTPUT_CSV):
        print(f"Resuming from existing file: {OUTPUT_CSV}")
        df = pd.read_csv(OUTPUT_CSV)
    else:
        print(f"Loading dataset: {INPUT_CSV}")
        df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} records.")

    if "description" not in df.columns:
        df["description"] = ""
    df["description"] = df["description"].fillna("").astype(str)

    limit = len(df) if MAX_ROWS is None else min(MAX_ROWS, len(df))

    # 筛选尚未完成（为空或上次报错 ERROR）的行
    pending = []
    for idx in range(limit):
        existing = df.at[idx, "description"].strip()
        if not existing or existing == "ERROR":
            pending.append((idx, build_prompt(df.iloc[idx])))

    skipped = limit - len(pending)
    print(f"Target rows: {limit} | Already done: {skipped} | Pending: {len(pending)} | Workers: {MAX_WORKERS}")

    if not pending:
        print("All target rows are already completed!")
        return

    start_time = time.time()
    processed = 0
    errors = 0

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_one, idx, prompt) for idx, prompt in pending]
            with tqdm(total=len(pending), desc="Generating descriptions", unit="row") as pbar:
                for fut in as_completed(futures):
                    idx, desc = fut.result()
                    df.at[idx, "description"] = desc
                    processed += 1
                    if desc == "ERROR":
                        errors += 1
                    pbar.update(1)

                    if processed % SAVE_EVERY == 0:
                        df.to_csv(OUTPUT_CSV, index=False)
    except KeyboardInterrupt:
        print("\nInterrupted by user! Saving current progress...")
    finally:
        df.to_csv(OUTPUT_CSV, index=False)

    duration = time.time() - start_time
    print(f"\nSaved {processed} newly processed records (errors: {errors}) in {duration:.1f}s ({duration/60:.2f} min).")
    print(f"Output file saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
