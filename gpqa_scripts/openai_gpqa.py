import requests
import json
from pathlib import Path
from datasets import load_dataset
import pandas as pd
import logging
import re
import time
import hashlib
import concurrent.futures
from tqdm import tqdm
from openai import OpenAI 
import argparse 
# --- Multi-GPU Configuration ---
NUM_GPUS = 2
BASE_PORT = 1801
SERVER_PORTS = [BASE_PORT + i for i in range(NUM_GPUS)]
SERVER_URLS = [f"http://127.0.0.1:{port}/v1" for port in SERVER_PORTS]

MAX_RETRIES = 3
RETRY_DELAY = 5
REQUEST_TIMEOUT = 300

CLIENTS = [OpenAI(api_key="not-needed", base_url=url, timeout=REQUEST_TIMEOUT) for url in SERVER_URLS]
# --- Results and Logging Configuration ---
RESULTS_DIR = "results_gpqa"
CSV_PATH = f"{RESULTS_DIR}/try.csv"
LOG_FILE = f"{RESULTS_DIR}/try_benchamrk.log"
ACCURACY_LOG_FILE = f"{RESULTS_DIR}/try_accuracy.log"

# --- Logging Setup ---
Path(RESULTS_DIR).mkdir(exist_ok=True)
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
accuracy_logger = logging.getLogger('accuracy_logger')
accuracy_handler = logging.FileHandler(ACCURACY_LOG_FILE)
accuracy_handler.setFormatter(logging.Formatter("%(message)s"))
accuracy_logger.addHandler(accuracy_handler)
accuracy_logger.setLevel(logging.INFO)

# --- System Prompt ---
SYSTEM_PROMPT = """You are an expert-level AI assistant specializing in biology, physics, and chemistry. You will be given extremely difficult, graduate-level multiple-choice questions.
Follow these steps precisely:
1.  Analyze the question and all options with deep, step-by-step reasoning.
2.  Leverage your extensive knowledge in the specific domain of the question.
3.  Your final answer MUST be in the format: \\boxed{X} (where X is A, B, C, or D).

This is a very challenging task. Be as accurate as possible.
"""

# --- Helper function to query the model (MODIFIED to accept server_url) ---
def get_model_response(prompt: str, model_name: str, client: OpenAI):

    messages = [
        {"role": "user", "content": prompt}
    ]
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.6,
                top_p=0.9,
                max_tokens=32768
            )
            model_response = response.choices[0].message.content
            match = re.search(r'\\boxed{([A-D])}', model_response)
            if match:
                return match.group(1).upper()
            else:
                final_choices = re.findall(r'\b([A-D])\b', model_response)
                if final_choices:
                    return final_choices[-1].upper()
                return ""
        except Exception as e:
            logging.error(f"API call to {client.base_url} failed (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
            time.sleep(RETRY_DELAY)
    return ""

# --- Main Benchmark Function ---
def evaluate_gpqa(model_name: str):
    columns = ["question_id", "actual_answer", "model_answer"]
    df = pd.read_csv(CSV_PATH) if Path(CSV_PATH).exists() else pd.DataFrame(columns=["question_id", "actual_answer", "model_answer"])
    processed_ids = set(df["question_id"].values)
    try:
        dataset = load_dataset("hendrydong/gpqa_diamond_mc", split="test", trust_remote_code=True)
    except Exception as e:
        logging.error(f"Failed to load GPQA dataset: {e}")
        return

    # --- Pre-processing logic (unchanged) ---
    prompts, answers, question_ids = [], [], []
    print("Scanning dataset for new questions...")
    for item in dataset:
        try:
            q_id = hashlib.md5(item['problem'].encode()).hexdigest()
            if q_id in processed_ids: continue
            actual_answer_match = re.search(r'\\boxed{([A-D])}', item['solution'])
            if not actual_answer_match: continue
            actual_answer = actual_answer_match.group(1).upper()
            prompt_body = re.sub(r'Please write your final answer.*', '', item['problem'], flags=re.DOTALL).strip()
            prompt = f"{SYSTEM_PROMPT}\n\n{prompt_body}"
            prompts.append(prompt)
            answers.append(actual_answer)
            question_ids.append(q_id)
        except KeyError as e: logging.error(f"Skipping entry due to missing key {e}: {item}")
    
    if not prompts:
        print("All questions already processed.")
    else:
        print(f"Found {len(prompts)} new questions to evaluate.")
    
    correct = 0
    start_df_index = len(df)

    def process_one_question(i):
        print(f"Processing question {i}/{len(prompts)}...")
        client_for_this_job = CLIENTS[i % NUM_GPUS]
        prompt = prompts[i]
        q_id = question_ids[i]
        actual_answer = answers[i]
        model_answer = get_model_response(prompt, model_name,  client_for_this_job)
        result = {"question_id": q_id, "actual_answer": actual_answer, "model_answer": model_answer}
        
        return i, result, model_answer, actual_answer

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = [executor.submit(process_one_question, i) for i in range(len(prompts))]
        
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(prompts), desc="Processing GPQA"):
            try:
                i, result, model_answer, actual_answer = future.result()              
                df.loc[start_df_index + i] = result
                try:
                    if abs(float(model_answer) - float(actual_answer)) < 1e-6:
                        correct += 1
                except:
                    if model_answer == actual_answer:
                        correct += 1              
                if (i + 1) % 20 == 0: 
                    print(f"\nCheckpointing progress at question {i + 1}...")
                    df.to_csv(CSV_PATH, index=False)

            except Exception as e:
                logging.error(f"A question failed during parallel processing: {e}")

    df.to_csv(CSV_PATH, index=False)
    
    full_df = pd.read_csv(CSV_PATH)
    total_correct = (full_df["actual_answer"] == full_df["model_answer"]).sum()
    total_processed = len(full_df)
    accuracy = total_correct / total_processed if total_processed > 0 else 0
    
    print("\n--- GPQA Benchmark Complete ---")
    print(f"Total Questions Processed: {total_processed}")
    print(f"Total Correct: {total_correct}")
    print(f"Final Accuracy: {accuracy:.4f}")
    logging.info(f"GPQA evaluation finished. Overall Accuracy: {accuracy:.4f} ({total_correct}/{total_processed})")
    accuracy_logger.info(f"GPQA, Accuracy: {accuracy:.4f}, Correct: {total_correct}, Total: {total_processed}")

# --- Main execution block ---
def main(model_name: str):
    print(f"Running GPQA Benchmark with {NUM_GPUS} parallel workers...")
    evaluate_gpqa(model_name)
    print("\n====================")
    print(f"Benchmark finished. Check '{CSV_PATH}', '{LOG_FILE}', and '{ACCURACY_LOG_FILE}' for details.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GPQA benchmark on local models.")
    parser.add_argument("--model", type=str, required=True, help="The model name served by your local llama-server (e.g., local-model).")
    args = parser.parse_args()
    main(model_name=args.model)
