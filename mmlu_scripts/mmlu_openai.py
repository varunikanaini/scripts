# In terminal 1 serve the model.
# example command : HIP_VISIBLE_DEVICES=7 ./llama.cpp/build/bin/llama-server -m ./DeepSeek-R1-Distill-Qwen-1.5B-gsm8k_v8_qat.gguf -c 32768 -n -1 --port 1399 -t 8 -ngl 28
# In terminal 2 run benchmarking script : python3 mmlu_openai.py --model "local-model"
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
import concurrent.futures
from tqdm import tqdm
from openai import OpenAI 
import argparse 


NUM_GPUS = 4

SERVER_PORTS = [8800 + i for i in range(NUM_GPUS)]
SERVER_URLS = [f"http://127.0.0.1:{port}/v1" for port in SERVER_PORTS]

CONTEXT_SIZE = 32768
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds
REQUEST_TIMEOUT = 60  # seconds
CLIENTS = [OpenAI(api_key="not-needed", base_url=url, timeout=REQUEST_TIMEOUT) for url in SERVER_URLS]

logging.basicConfig(filename="results_mmlu/mmlu_benchmark_dheyo_v1.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

SYSTEM_PROMPT= """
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

accuracy_logger = logging.getLogger('accuracy')
accuracy_handler = logging.FileHandler('results_mmlu/mmlu_accuracy.log')
accuracy_handler.setFormatter(logging.Formatter("%(message)s"))
accuracy_logger.addHandler(accuracy_handler)
accuracy_logger.setLevel(logging.INFO)

def run_llama_cpp_deepseek(prompt: str, model_name: str, client: OpenAI):
    """
    Sends a prompt to a specific local server using a dedicated OpenAI client instance,
    including all custom llama.cpp sampler parameters.
    """
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                stream=False,
                temperature=0.6,
                top_p=0.95,
                max_tokens=32768,
                extra_body={
                    "samplers": "edkypmxt",
                    "dynatemp_range": 0,
                    "dynatemp_exponent": 1,
                    "top_k": 40,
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
                }
            )
            
            model_response = response.choices[0].message.content
            match = re.search(r'Answer:\s*([A-D])', model_response, re.IGNORECASE)
            if match:
                return match.group(1).upper()
            else:
                last_lines = model_response.split('\n')[-3:]
                for line in last_lines:
                    line = line.strip().upper()
                    if line in ['A', 'B', 'C', 'D']:
                        return line
                    match = re.search(r'\b[A-D]\b', line)
                    if match:
                        return match.group(0)
                logging.warning(f"No valid answer found in response: {model_response}")
                return ""
        except Exception as e:
            logging.error(f"Unexpected error on {client.base_url} (attempt {attempt + 1}): {str(e)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
    logging.error(f"All {MAX_RETRIES} attempts failed for a prompt on {client.base_url}.")
    return ""

def evaluate_mmlu_multigpu(task: str, model_name: str):
    output_file = "results_mmlu/mmlu_responses_multigpu.csv"
    if Path(output_file).exists():
        df = pd.read_csv(output_file)
    else:
        df = pd.DataFrame(columns=["question", "task", "actual_answer", "model_answer"])

    try:
        dataset = load_dataset("lukaemon/mmlu", task, split="test", trust_remote_code=True)
    except Exception as e:
        logging.error(f"Failed to load dataset for task {task}: {str(e)}")
        return 0

    prompts, answers = [], []
    for d in dataset:
        try:
            prompt = f"{d['input']}\n\nA) {d['A']}\nB) {d['B']}\nC) {d['C']}\nD) {d['D']}\nAnswer: "
            prompts.append(prompt)
            answers.append(str(d['target']).strip())
        except KeyError as e:
            logging.error(f"Skipping dataset entry due to missing key {e}: {d}")
            continue

    total = len(prompts)
    if total == 0:
        logging.error(f"No valid prompts for task {task}")
        return 0
    
    correct = 0
    start_df_index = len(df)

    def process_one_question(i):
        client_for_this_job = CLIENTS[i % NUM_GPUS]
        prompt = prompts[i]
        model_answer = run_llama_cpp_deepseek(prompt, model_name, client_for_this_job)
        actual_answer = answers[i]
        result = {
            "question": prompt,
            "task": task,
            "actual_answer": actual_answer,
            "model_answer": model_answer
        }
        return i, result, model_answer, actual_answer
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = [executor.submit(process_one_question, i) for i in range(total)]       
        for future in tqdm(concurrent.futures.as_completed(futures), total=total, desc=f"Processing {task}"):
            try:
                i, result, model_answer, actual_answer = future.result()
                if model_answer == actual_answer:
                    correct += 1
                df.loc[start_df_index + i] = result
                if (i + 1) % 50 == 0:
                    print(f"\nCheckpointing progress for task {task} at question {i + 1}...")
                    df.to_csv(output_file, index=False)               
            except Exception as e:
                logging.error(f"A question failed during parallel processing for task {task}: {e}")

    print(f"\nFinal save for task {task}...")
    df.to_csv(output_file, index=False)
    
    accuracy = correct / total if total > 0 else 0
    logging.info(f"Task {task} completed. Accuracy: {accuracy:.4f}")
    accuracy_logger.info(f"Task: {task}, Accuracy: {accuracy:.4f}")
    return accuracy

def main(model_name: str):
    print(f"Starting MMLU benchmark with {NUM_GPUS} parallel workers.")
    for mmlu_task in mmlu_task_list:
        print(f"Running MMLU {mmlu_task}...")
        mmlu_score = evaluate_mmlu_multigpu(mmlu_task,model_name)
        print(f"MMLU accuracy for {mmlu_task}: {mmlu_score:.4f}\n====================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MMLU benchmark on local models.")
    parser.add_argument("--model", type=str, required=True, help="The model name served by your local llama-server (e.g., local-model).")
    args = parser.parse_args()
    main(model_name=args.model)