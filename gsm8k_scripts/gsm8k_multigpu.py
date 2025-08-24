import requests
import pandas as pd
from datasets import load_dataset
from pathlib import Path
import re
from fractions import Fraction
import concurrent.futures
import time

NUM_GPUS = 4
# Config
SERVER_PORTS = [8900 + i for i in range(NUM_GPUS)]
SERVER_URLS = [f"http://127.0.0.1:{port}/v1/chat/completions" for port in SERVER_PORTS]
CONTEXT_SIZE = 32768

SYSTEM_PROMPT="""
                You are a helpful math assistant. Solve the given math problem step by step, providing a clear explanation. 
                Always end your response with the final answer in the format: #### [Your Answer]
                Ensure the answer is a single number or a concise phrase (e.g., 'yes' or 'no') as required by the problem.
                Do not include LaTeX (e.g., \\boxed{}) or other formatting in the final answer line.
                Example response:
                    Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.
                    She makes 9 * 2 = $<<9*2=18>>18 every day at the farmer’s market.
                    #### 18
                """
def clean_answer(answer):
    """
    Clean the answer by extracting the value after '####' or from LaTeX (e.g., \boxed{}), 
    removing formatting (e.g., $, commas, tags), and converting fractions to decimals.
    Returns a standardized string representation of the answer.
    """
    if not answer:
        return "ERROR"
    
    # Convert to string and strip whitespace
    answer = str(answer).strip()
    # Remove <think> tags and their content
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)
    
    # Extract value after '####' if present
    if '####' in answer:
        answer = answer.split('####')[-1].strip()
    
    # Extract value from LaTeX (e.g., \boxed{18} or \boxed{\frac{1}{2}})
    boxed_match = re.search(r'\\boxed\{([^}]*)\}', answer)
    if boxed_match:
        answer = boxed_match.group(1).strip()
    
    # Remove dollar signs, commas, and other formatting
    answer = answer.replace('$', '').replace(',', '')
    
    # Handle LaTeX fractions (e.g., "\frac{1}{2}")
    fraction_match = re.search(r'\\frac\{(\d+)\}\{(\d+)\}', answer)
    if fraction_match:
        num, denom = map(int, fraction_match.groups())
        try:
            return str(float(Fraction(num, denom)))
        except ZeroDivisionError:
            return "ERROR"
    
    # Handle plain fractions (e.g., "1/2")
    plain_fraction_match = re.search(r'\b(\d+)/(\d+)\b', answer)
    
    if plain_fraction_match:
        num, denom = map(int, plain_fraction_match.groups())
        try:
            return str(float(Fraction(num, denom)))
        except ZeroDivisionError:
            return "ERROR"
    
    # Extract numerical answer (integers or decimals) from anywhere in the string
    num_match = re.search(r'\b-?\d*\.?\d+\b', answer)
    if num_match:
        result = num_match.group(0).strip()
        try:
            return str(float(result))  # Normalize to remove trailing zeros
        except ValueError:
            return result
    
    # Extract yes/no answers
    yes_no_match = re.search(r'\b(yes|no)\b', answer, re.IGNORECASE)
    if yes_no_match:
        return yes_no_match.group(0).lower()
    
    # Fallback: extract last number if present, to handle "Final Answer: 18"
    last_num_match = re.search(r'\b-?\d*\.?\d+\b', answer[::-1][::-1])  # Search from end
    if last_num_match:
        result = last_num_match.group(0).strip()
        try:
            return str(float(result))
        except ValueError:
            return result
    
    # Fallback: return the cleaned answer
    return answer.strip()

def run_llama_cpp_prompt(prompt, server_url):
    payload = {
        
        "stream": False,
        "samplers": "edkypmxt",
        "temperature": 0.6,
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
        "max_tokens": 32768,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }
    try:
        response = requests.post(server_url, json=payload)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            print(f"Error: {response.status_code} - {response.text}")
            return "ERROR"
    except Exception as e:
        print(f"An unexpected error occurred while reaching the model: {str(e)}")
        return "ERROR"

def evaluate_gsm8k_multi_gpu(start_index=0, output_file="results_gsm8k/ZD_1.csv"):
    # Initialize or load CSV for logging
    if Path(output_file).exists():
        df = pd.read_csv(output_file)
    else:
        df = pd.DataFrame(columns=["question", "actual_answer", "model_answer", "cleaned_model_answer", "cleaned_actual_answer"])
    
    # Load GSM8K dataset
    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")
    print("GSM8K dataset loaded.")
    
    # Prepare prompts and answers
    # one_shot_example_question = "Natalia sold 48 liters of milk in the morning. In the afternoon, she sold 27 liters less than in the morning. How many liters of milk did she sell in total?"
    # one_shot_example_answer = (
    #     "In the morning, Natalia sold 48 liters of milk.\n"
    #     "In the afternoon, she sold 27 liters less, so she sold 48 - 27 = 21 liters.\n"
    #     "In total, she sold 48 + 21 = 69 liters.\n"
    #     "\\boxed{69}"
    # )
    prompts = [ SYSTEM_PROMPT + f"Solve the following problem step by step: {d['question']}\nAlways end your response with the final answer in the format: #### [Your Answer]" for d in dataset]
    
    # prompts = [
    #     SYSTEM_PROMPT + 
    #     f"Solve the following math problems by reasoning step-by-step.\n\n"
    #     f"Question: {one_shot_example_question}\n"
    #     f"Answer: {one_shot_example_answer}\n\n"
    #     f"Question: {d['question']}\n"
    #     f"Answer:"
    #     for d in dataset
    # ]
    answers = [str(d["answer"]).split("####")[-1].strip() for d in dataset]

    total = len(prompts)
    correct = 0

    def process_one(i):
        start = time.time()
        url = SERVER_URLS[i % NUM_GPUS]
        prompt = prompts[i]
        print(f"Processing question {i+1}/{total}... on server {url}")
        model_answer = run_llama_cpp_prompt(prompt, url).strip()
        
        # Clean both model and actual answers for comparison
        cleaned_model_answer = clean_answer(model_answer)
        cleaned_actual_answer = clean_answer(answers[i])
        end = time.time()
        print(f"Question {i+1}: Cleaned Model Answer: '{cleaned_model_answer}', Cleaned Actual Answer: '{cleaned_actual_answer}', Time: {end - start:.4f}s\n")

        result = {
            "question": prompts[i],
            "actual_answer": answers[i],
            "model_answer": model_answer,
            "cleaned_model_answer": cleaned_model_answer,
            "cleaned_actual_answer": cleaned_actual_answer
        }
        return i, result, cleaned_model_answer, cleaned_actual_answer

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = [executor.submit(process_one, i) for i in range(start_index, total)]
        for future in concurrent.futures.as_completed(futures):
            try:
                i, result, cleaned_model_answer, cleaned_actual_answer = future.result()
                df.loc[i] = result
                try:
                    if abs(float(cleaned_model_answer) - float(cleaned_actual_answer)) < 1e-6:
                        correct += 1
                except (ValueError, TypeError):
                    if cleaned_model_answer == cleaned_actual_answer:
                        correct += 1

                if (i + 1) % 50 == 0:
                    print(f"Saving progress at question {i + 1}...")
                    df.to_csv(output_file, index=False)
            except Exception as e:
                print(f"Future processing failed for a question: {e}")

    # Save final results
    df.to_csv(output_file, index=False)

    # Calculate and return accuracy 
    accuracy = correct / (total - start_index) if total > start_index else 0  
    print(f"GSM8K Accuracy: {accuracy:.4f} ({correct}/{total - start_index} correct)")
    return accuracy

def main():
    
    print("Running GSM8K benchmark with multi-GPU llama.cpp setup..., num gpus=", NUM_GPUS)
    start_time = time.time()
    gsm_score = evaluate_gsm8k_multi_gpu(start_index=0, output_file="results_gsm8k/ZD.csv")
    end_time = time.time()
    print(f"GSM8K benchmark completed in {end_time - start_time:.2f} seconds.")
    print(f"GSM8K Accuracy: {gsm_score:.4f}")
    print(f"Final Accuracy: {gsm_score:.4f}")

if __name__ == "__main__":
    main()
