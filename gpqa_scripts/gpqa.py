# In terminal 1 serve the model.
# example command : HIP_VISIBLE_DEVICES=7 ./llama.cpp/build/bin/llama-server -m ./DeepSeek-R1-Distill-Qwen-1.5B-gsm8k_v8_qat.gguf -c 32768 -n -1 --port 1399 -t 8 -ngl 28
# In terminal 2 run : python3 gpqa.py # To run pass@1
# This script contains both system_prompt + user_prompt
import requests
import json
from pathlib import Path
from datasets import load_dataset
import pandas as pd
import logging
import re
import time
import hashlib

# --- Configuration ---
SERVER_URL = "http://127.0.0.1:2006/v1/chat/completions" # Your server URL
RESULTS_DIR = "results"
CSV_PATH = f"{RESULTS_DIR}/UNSLOTH_Q5_K_M.csv"
LOG_FILE = f"{RESULTS_DIR}/UNSLOTH_Q5_K_M.log"
ACCURACY_LOG_FILE = f"{RESULTS_DIR}/UNSLOTH_Q5_K_M.log"

# Model and Request Parameters
MAX_RETRIES = 3
RETRY_DELAY = 5
REQUEST_TIMEOUT = 120

# --- Logging Setup ---
Path(RESULTS_DIR).mkdir(exist_ok=True)
logging.basicConfig(filename=LOG_FILE, level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")
accuracy_logger = logging.getLogger('accuracy_logger')
accuracy_handler = logging.FileHandler(ACCURACY_LOG_FILE)
accuracy_handler.setFormatter(logging.Formatter("%(message)s"))
accuracy_logger.addHandler(accuracy_handler)
accuracy_logger.setLevel(logging.INFO)

# --- Helper function to query the model ---
def get_model_response(prompt):
    """
    Sends a prompt to the local LLM server and returns the parsed solution.
    """
    # Updated system prompt to match the dataset's answer format
    system_prompt = """You are an expert-level AI assistant specializing in biology, physics, and chemistry. You will be given extremely difficult, graduate-level multiple-choice questions.

Follow these steps precisely:
1.  Analyze the question and all options with deep, step-by-step reasoning.
2.  Leverage your extensive knowledge in the specific domain of the question.
3.  Your final answer MUST be in the format: \\boxed{X} (where X is A, B, C, or D).

This is a very challenging task. Be as accurate as possible.
"""
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "stream": False, "temperature": 0.6, "top_k": 40, "top_p": 0.9, "max_tokens": 32768
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(SERVER_URL, json=payload, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            model_response = response.json()["choices"][0]["message"]["content"]
            logging.debug(f"Prompt: {prompt[:100]}...\nRaw response: {model_response}")

            # --- UPDATED REGEX to find the \\boxed{X} format ---
            match = re.search(r'\\boxed{([A-D])}', model_response)
            if match:
                return match.group(1).upper()
            else:
                # Fallback: search for the last occurrence of A,B,C,D as a standalone choice
                final_choices = re.findall(r'\b([A-D])\b', model_response)
                if final_choices:
                    logging.warning(f"Used fallback (last letter match) to find answer in: {model_response}")
                    return final_choices[-1].upper()

                logging.error(f"Could not find a valid boxed answer A, B, C, or D in response: {model_response}")
                return ""

        except requests.exceptions.RequestException as e: logging.error(f"Request failed (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
        except (KeyError, IndexError) as e: logging.error(f"Failed to parse response JSON (attempt {attempt + 1}/{MAX_RETRIES}): {e}\nResponse Text: {response.text}")
        except Exception as e: logging.error(f"An unexpected error occurred (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
        if attempt < MAX_RETRIES - 1: time.sleep(RETRY_DELAY)

    logging.error(f"All {MAX_RETRIES} attempts failed for a prompt. Returning empty answer.")
    return ""

# --- Main Benchmark Function ---
def evaluate_gpqa():
    columns = ["question_id", "actual_answer", "model_answer"]
    df = pd.read_csv(CSV_PATH) if Path(CSV_PATH).exists() else pd.DataFrame(columns=columns)
    processed_ids = set(df["question_id"].values)
    try:
        dataset = load_dataset("hendrydong/gpqa_diamond_mc", split="test", trust_remote_code=True)
    except Exception as e:
        logging.error(f"Failed to load GPQA dataset: {e}")
        return

    prompts, answers, question_ids = [], [], []
    for item in dataset:
        try:
            problem_text = item['problem']
            q_id = hashlib.md5(problem_text.encode()).hexdigest()

            if q_id in processed_ids:
                continue

            # --- UPDATED PARSING for the dataset's ground truth ---
            actual_answer_match = re.search(r'\\boxed{([A-D])}', item['solution'])
            if not actual_answer_match:
                logging.warning(f"Could not parse correct answer from '{item['solution']}'. Skipping item.")
                continue
            actual_answer = actual_answer_match.group(1).upper()

            # --- Clean up the prompt by removing the redundant instruction ---
            prompt = re.sub(r'Please write your final answer in the form of.*', '', problem_text, flags=re.DOTALL).strip()

            prompts.append(prompt)
            answers.append(actual_answer)
            question_ids.append(q_id)
            
        except KeyError as e: 
            logging.error(f"Skipping dataset entry due to missing key {e}: {item}")
        continue
    
    if not prompts:
        print("All questions have already been processed. Exiting.")
        logging.info("All questions from the dataset are already in the CSV. No new evaluation needed.")
        return
        
    for i in range(len(prompts)):
        model_answer = get_model_response(prompts[i])
        actual_answer = answers[i]
        q_id = question_ids[i]
        print(f"--- Question {i+1}/{len(prompts)} (ID: {q_id[:8]}...) ---")
        print(f"Model Answer:    '{model_answer}'")
        print(f"Correct Answer:  '{actual_answer}'")
        if actual_answer == model_answer: print("Result: CORRECT")
        else: print("Result: INCORRECT")
        print("-" * 35)
        new_row = pd.DataFrame([{"question_id": q_id, "actual_answer": actual_answer, "model_answer": model_answer}])
        df = pd.concat([df, new_row], ignore_index=True)
        if (i + 1) % 10 == 0:
            print(f"\nProgress: {i+1}/{len(prompts)} questions done. Saving results...\n")
            df.to_csv(CSV_PATH, index=False)
            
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
def main():
    print("Running GPQA Benchmark...")
    evaluate_gpqa()
    print("\n====================")
    print(f"Benchmark finished. Check '{CSV_PATH}', '{LOG_FILE}', and '{ACCURACY_LOG_FILE}' for details.")

if __name__ == "__main__":
    main()
    
    
# HIP_VISIBLE_DEVICES=7 ./llama.cpp/build/bin/llama-server   -m ../DeepSeek-R1-Distill-Qwen-1.5B/DeepSeek-R1-Distill-Qwen-1.5B-Q8_0.gguf   -c 32768   -n -1   --port 1401   -t 8   -ngl 28
