
import requests
import time
import os


def create_reasoning_prompt(sentence, target_aspect, sentiment_score, expression_type):
    sentiment_mapping = {
        -1: "negative",
        0: "neutral",
        1: "positive"
    }

    type_mapping = {
        "Y": "implicit",
        "N": "explicit"
    }

    sentiment_polarity = sentiment_mapping[sentiment_score]
    consensus_type = type_mapping[expression_type]

    return f"""# Role
You are a senior sentiment analysis expert who excels at extracting deep emotional meanings from texts.

# Task Background
We have conducted multi-model analysis on the following sentence and reached a consensus:

The emotional expression of this sentence towards "{target_aspect}" is identified as: {consensus_type}.

The expressed sentiment polarity is: {sentiment_polarity}.

# Original Information
Sentence: {sentence}

Target Aspect: {target_aspect}

# Your Tasks
Please complete the following tasks based on the above consensus:

1. Generate Reasoning Explanation:

If it is explicit expression, please focus on analyzing the directly appearing emotional words or opinion words in the sentence, and explain how they express {sentiment_polarity} sentiment.

If it is implicit expression, please focus on discovering the implicit clues, factual descriptions, or common sense associations in the sentence, and step by step reason how they imply {sentiment_polarity} sentiment.

2. Generate Similar Example Sentence:

Based on the same target aspect and sentiment polarity, create 1 completely new {consensus_type} sentiment example sentence with different expression methods.

Requirements: The sentence must be natural and fluent.

# Output Format
Please strictly follow the following format, which will be used for automatic parsing:

[Reasoning Explanation]: (Your explanation text)

[Generated Example]: (Your example sentence)"""


def call_qwen_api(prompt, max_retries=3):
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

    headers = {
        "Authorization": "Bearer sk-",
        "Content-Type": "application/json"
    }

    data = {
        "model": "qwen3-max",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        },
        "parameters": {
            "result_format": "message"
        }
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)

            if response.status_code == 200:
                result = response.json()
                return result["output"]["choices"][0]["message"]["content"].strip()

            print(f"API请求失败: {response.status_code}")
            print(response.text)

        except Exception as e:
            print(f"API调用异常: {e}")

        if attempt < max_retries - 1:
            time.sleep(2)

    return None


def process_reasoning_generation():
    input_file = "Train.seg"
    output_file = "qwen_result.txt"

    if not os.path.exists(input_file):
        print(f"文件不存在: {input_file}")
        return

    with open(input_file, "r", encoding="utf-8") as fin:
        lines = [line.strip() for line in fin if line.strip()]

    samples = []

    for i in range(0, len(lines), 4):
        samples.append((lines[i], lines[i + 1], lines[i + 2], lines[i + 3]))

    with open(output_file, "w", encoding="utf-8") as fout:
        for idx, (sentence, aspect, label, implicit_label) in enumerate(samples):
            print(f"{idx + 1}/{len(samples)}")

            prompt = create_reasoning_prompt(
                sentence,
                aspect,
                int(label),
                implicit_label
            )

            response = call_qwen_api(prompt)

            if not response:
                response = "ERROR: API调用失败"

            fout.write(
                f"{sentence}\n"
                f"{aspect}\n"
                f"{label}\n"
                f"{implicit_label}\n"
                f"{response}\n"
            )

            fout.flush()
            time.sleep(1.2)

    print(f"保存到: {output_file}")


if __name__ == "__main__":
    process_reasoning_generation()