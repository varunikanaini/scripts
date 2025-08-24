import requests
import pandas as pd
from datasets import load_dataset
from pathlib import Path
import re
from fractions import Fraction

# Configuration
# SERVER_URL = "http://127.0.0.1:1299/v1/chat/completions"
SERVER_URL = "http://127.0.0.1:6566/v1/chat/completions" #quantized_version
# SERVER_URL = "http://127.0.0.1:1700/v1/chat/completions" #unsloth
CONTEXT_SIZE = 2048

# Helper function to clean and standardize answers
import re
from fractions import Fraction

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
# Helper function to send requests to the model
def run_llama_cpp_deepseek(prompt):
    payload = {
        "prompt": prompt,
        "stream": False,
        "samplers": "edkypmxt",
        "temperature": 0.8,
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
        # --- FIX IS HERE ---
        "max_tokens": 1024, # Changed from -1 to a positive integer
        # -------------------
        "messages": [
            {
                "role": "system",
                "content": """
                You are a helpful math assistant. Solve the given math problem step by step, providing a clear explanation. 
                Always end your response with the final answer in the format: #### [Your Answer]
                Ensure the answer is a single number or a concise phrase (e.g., 'yes' or 'no') as required by the problem.
                Do not include LaTeX (e.g., \\boxed{}) or other formatting in the final answer line.
                Example response:
                    Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.
                    She makes 9 * 2 = $<<9*2=18>>18 every day at the farmer’s market.
                    #### 18
                """
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    }
    try:
        response = requests.post(SERVER_URL, json=payload)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            print(f"Error: {response.status_code} - {response.text}")
            return "ERROR"
    except Exception as e:
        print(f"An unexpected error occurred while reaching deepseek model: {str(e)}")
        return "ERROR"
  

# Benchmark: GSM8K
def evaluate_gsm8k(start_index=0, output_file="gsm8k_unslothq5_k_m_pass1.csv"):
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
    prompts = [f"Solve the following problem step by step: {d['question']}\nAlways end your response with the final answer in the format: #### [Your Answer]" for d in dataset]
    answers = [str(d["answer"]).split("####")[-1].strip() for d in dataset]
    
    correct, total = 0, len(prompts)
    for i in range(start_index, total):
        print(f"Processing question {i + 1}/{total}...")
        response = run_llama_cpp_deepseek(prompts[i])
        
        # Extract model answer (raw response for logging)
        model_answer = response.strip()
        
        # Clean both model and actual answers for comparison
        cleaned_model_answer = clean_answer(model_answer)
        cleaned_actual_answer = clean_answer(answers[i])
        
        print(f"Question {i + 1}:")
        # print(f"Prompt: {prompts[i]}")
        # print(f"Raw Model Answer: {model_answer}")
        print(f"Cleaned Model Answer: {cleaned_model_answer}")
        # print(f"Raw Actual Answer: {answers[i]}")
        print(f"Cleaned Actual Answer: {cleaned_actual_answer}\n")
        
        # Check if the cleaned answers match
        match = False
        try:
            # Try numerical comparison if both answers are numbers
            model_num = float(cleaned_model_answer)
            actual_num = float(cleaned_actual_answer)
            if abs(model_num - actual_num) < 1e-6:  # Allow for floating-point precision
                match = True
                correct += 1
        except ValueError:
            # Non-numerical answers; fall back to string comparison
            if cleaned_model_answer == cleaned_actual_answer:
                match = True
                correct += 1
        
        if not match:
            print(f"Mismatch detected for question {i + 1}:")
            # print(f"Prompt: {prompts[i]}")
            # print(f"Raw Model Answer: {model_answer}")
            print(f"Cleaned Model Answer: {cleaned_model_answer}")
            # print(f"Raw Actual Answer: {answers[i]}")
            print(f"Cleaned Actual Answer: {cleaned_actual_answer}\n")
        
        # Log to DataFrame
        df.loc[i, "question"] = prompts[i]
        df.loc[i, "actual_answer"] = answers[i]
        df.loc[i, "model_answer"] = model_answer
        df.loc[i, "cleaned_model_answer"] = cleaned_model_answer
        df.loc[i, "cleaned_actual_answer"] = cleaned_actual_answer
        
        # Save to CSV every 10 questions
        if (i + 1) % 10 == 0:
            print(f"Saving progress at question {i + 1}...")
            df.to_csv(output_file, index=False)
    
    # Save final results
    df.to_csv(output_file, index=False)
    
    # Calculate and return accuracy
    accuracy = correct / (total - start_index) if total > start_index else 0
    print(f"GSM8K Accuracy: {accuracy:.4f} ({correct}/{total - start_index} correct)")
    return accuracy

# Main function to run GSM8K benchmarks
def main():
    print("Running GSM8K benchmark...")
    gsm8k_score = evaluate_gsm8k(start_index=0, output_file="gsm8k_QAT_v8_pass1.csv")
    print(f"Final GSM8K Accuracy: {gsm8k_score:.4f}")

if __name__ == "__main__":
    main()
