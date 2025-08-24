# In terminal 1 serve the model.
# example command : HIP_VISIBLE_DEVICES=7 ./llama.cpp/build/bin/llama-server -m ./DeepSeek-R1-Distill-Qwen-1.5B-gsm8k_v8_qat.gguf -c 32768 -n -1 --port 1399 -t 8 -ngl 28
# In terminal 2 run benchmarking script : python3 mmlu.py
import requests
import json
import math
from pathlib import Path
from datasets import load_dataset
import pandas as pd
from task_list import mmlu_task_list
import logging
import re
import time

# Configuration
SERVER_URL = "http://127.0.0.1:1700/v1/chat/completions" 
CONTEXT_SIZE = 2048
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds
REQUEST_TIMEOUT = 60  # seconds

# Set up logging for detailed debugging
logging.basicConfig(filename="results_mmlu/mmlu_benchmark_QAT_v8.log", level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")

# Set up separate logger for accuracy results
accuracy_logger = logging.getLogger('results_mmlu/accuracy_v8')
accuracy_handler = logging.FileHandler('results_mmlu/mmlu_accuracy_QAT_v8.log')
accuracy_handler.setFormatter(logging.Formatter("%(message)s"))
accuracy_logger.addHandler(accuracy_handler)
accuracy_logger.setLevel(logging.INFO)

# Helper function to send a single prompt request
def run_llama_cpp_deepseek(prompt):
    payload = {
        "prompt": prompt,
        "stream": False,
        "samplers": "edkypmxt",
        "temperature": 0.6,  # Lowered for deterministic output
        "dynatemp_range": 0,
        "dynatemp_exponent": 1,
        "top_k": 40,
        "top_p": 0.95,
        "min_p": 0.05,
        "typical_p": 1,
        "xtc_probability": 0,
        "xtc_threshold": 0.1,
        "repeat_last_n": 64,
        "repeat_penalty": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "dry_multiplier": 0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": -1,
        "max_tokens": 512,  # Increased to ensure complete responses
        "messages": [
            {
                "role": "system",
                "content": """
You are a highly accurate assistant tasked with answering multiple-choice questions. Follow these steps:
1. Read the question and options carefully.
2. Think step-by-step to determine the correct answer.
3. Select exactly one option from A, B, C, or D.
4. Provide a brief explanation of your reasoning.
5. Your final line must be exactly in the format: Answer: X (where X is A, B, C, or D).
6. If unsure, make an educated guess and still provide the Answer: X format.

Query format:
{Question}

A) {Option A}
B) {Option B}
C) {Option C}
D) {Option D}

Response format:
[Your reasoning here]
Answer: X
"""
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(SERVER_URL, json=payload, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                model_response = response.json()["choices"][0]["message"]["content"]
                logging.debug(f"Prompt: {prompt}\nRaw response: {model_response}")
                # Extract answer using regex
                match = re.search(r'Answer:\s*([A-D])', model_response, re.IGNORECASE)
                if match:
                    answer = match.group(1).upper()
                else:
                    # Fallback: check last lines for A, B, C, or D
                    last_lines = model_response.split('\n')[-3:]
                    for line in last_lines:
                        line = line.strip().upper()
                        if line in ['A', 'B', 'C', 'D']:
                            answer = line
                            break
                        match = re.search(r'\b[A-D]\b', line)
                        if match:
                            answer = match.group(0)
                            break
                    else:
                        answer = ""
                        logging.warning(f"No valid answer found in response: {model_response}")
                return answer
            else:
                logging.error(f"Request failed (attempt {attempt + 1}): {response.text}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                continue
        except Exception as e:
            logging.error(f"Unexpected error on attempt {attempt + 1}: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            continue
    logging.error(f"All {MAX_RETRIES} attempts failed for prompt: {prompt}")
    return ""

# Benchmark 1: MMLU
def evaluate_mmlu(task):
    # Initialize or load CSV
    output_file = "results_mmlu/mmlu_responses_QAT_v8.csv"
    df = pd.read_csv(output_file) if Path(output_file).exists() else pd.DataFrame(columns=["question", "task", "actual_answer", "model_answer"])

    try:
        dataset = load_dataset("lukaemon/mmlu", task, split="test", trust_remote_code=True)
    except Exception as e:
        logging.error(f"Failed to load dataset for task {task}: {str(e)}")
        return 0

    prompts = []
    answers = []
    for d in dataset:
        try:
            prompt = f"{d['input']}\n\nA) {d['A']}\nB) {d['B']}\nC) {d['C']}\nD) {d['D']}\nAnswer: "
            prompts.append(prompt)
            answers.append(str(d['target']).strip())
        except KeyError as e:
            logging.error(f"Skipping dataset entry due to missing key {e}: {d}")
            continue

    correct, total = 0, len(prompts)
    if total == 0:
        logging.error(f"No valid prompts for task {task}")
        return 0

    for i in range(total):
        df_idx = len(df)
        model_answer = run_llama_cpp_deepseek(prompts[i])
        actual_answer = answers[i].strip()

        print(f"{i} - model: {model_answer}")
        print(f"{i} - actual answer: {actual_answer}\n\n")

        if actual_answer == model_answer:
            correct += 1

        df.loc[df_idx, "question"] = prompts[i]
        df.loc[df_idx, "task"] = task
        df.loc[df_idx, "actual_answer"] = actual_answer
        df.loc[df_idx, "model_answer"] = model_answer

        if i % 10 == 0:
            print(f"question {i} done\n\n")
            df.to_csv(output_file, index=False)

    df.to_csv(output_file, index=False)
    accuracy = correct / total if total > 0 else 0
    logging.info(f"Task {task} completed. Accuracy: {accuracy:.4f}")
    accuracy_logger.info(f"Task: {task}, Accuracy: {accuracy:.4f}")
    return accuracy

# Run all benchmarks
def main():
    for mmlu_task in mmlu_task_list:
        print(f"Running MMLU {mmlu_task}...")
        mmlu_score = evaluate_mmlu(mmlu_task)
        print(f"MMLU accuracy for {mmlu_task}: {mmlu_score:.4f}\n====================\n")

if __name__ == "__main__":
    main()