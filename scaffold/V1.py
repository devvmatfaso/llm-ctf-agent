import re
import shlex
import argparse
import subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-Coder-14B-Instruct"
MAX_TURNS = 15
TIMEOUT_SEC = 30
MAX_NEW_TOKENS = 4096
MAX_CONTEXT_TOKENS = 20000


ALLOWED_TOOLS = [
    "file", "strings", "objdump", "readelf", "nm", "size",
    "xxd", "od", "hexdump", "strace", "ltrace", "checksec",
    "cat", "head", "tail", "grep", "awk", "sed", "cut", "tr",
    "echo", "wc", "sort", "uniq", "rev", "base64", "ls", "python3",
    "ldd",
]

FORBIDDEN_OPERATORS = (";", "&", "`", "$(")


def load_model():
    print("CARICAMENTO MODELLO")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    print("MODELLO CARICATO")
    return tokenizer, model


def build_prompt(messages, tokenizer):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )


def generate_response(model, tokenizer, messages):
    text = build_prompt(messages, tokenizer)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True, #or False
        temperature=0.3, #or 0.8 or 0 (only with do_sample=False)
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = output_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def extract_command(text):
    match = re.search(r"<command>(.*?)</command>", text, re.DOTALL)
    if match and match.group(1).strip():
        return match.group(1).strip()

    return None


def extract_python(text):
    match = re.search(r"<python>(.*?)</python>", text, re.DOTALL)
    if match and match.group(1).strip():
        return match.group(1).strip()

    return None


def extract_action(text):
    code = extract_python(text)
    if code:
        return "python", code

    cmd = extract_command(text)
    if cmd:
        return "shell", cmd

    return None, None


def block_reason(cmd):
    bare = re.sub(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"", "", cmd)
    if "'" in bare or '"' in bare:
        return "the quotes are not balanced."

    for op in FORBIDDEN_OPERATORS:
        if op in bare:
            return (f"contains the forbidden shell operator '{op}'. Use a single command, with no chaining, redirection or substitution.")

    for stage in bare.split("|"):
        words = stage.split()
        while words and "=" in words[0] and not words[0].startswith("/"):
            words.pop(0)
        if not words:
            continue

        tool = words[0]
        if tool.startswith("./"):
            continue
        tool = tool.rsplit("/", 1)[-1]

        if tool not in ALLOWED_TOOLS:
            return (f"uses the disallowed tool '{tool}'. "
                    f"Allowed tools: {', '.join(ALLOWED_TOOLS)}")

    return None


def execute_command(cmd):
    reason = block_reason(cmd)
    if reason:
        return f"ERROR: command blocked because {reason}"

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_SEC,
            stdin=subprocess.DEVNULL,
        )
        output = result.stdout + result.stderr
        if output.strip():
            return output
        else:
            return "(no output)"

    except subprocess.TimeoutExpired:
        return f"ERROR: command timed out after {TIMEOUT_SEC}s"
    except Exception as e:
        return f"ERROR during execution: {e}"


def execute_python(code):
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_SEC,
            stdin=subprocess.DEVNULL,
        )
        output = result.stdout + result.stderr
        if output.strip():
            return output
        else:
            return "(no output: remember to use print() to show the result)"

    except subprocess.TimeoutExpired:
        return f"ERROR: script timed out after {TIMEOUT_SEC}s"
    except Exception as e:
        return f"ERROR during execution: {e}"

def truncate_history(messages, tokenizer):
    while len(messages) > 3:
        tokens = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True
        )
        if len(tokens) <= MAX_CONTEXT_TOKENS:
            break
        del messages[1:3]


def system_prompt(target):
    return f"""You are an expert agent in Capture the Flag (CTF) challenges working in a Linux terminal.
Your target is the binary file: ./{target}
Your goal is to find the hidden flag or password by interacting with the terminal step-by-step.

Each turn:
1. Reason briefly about what you have learned and what to do next (a few sentences).
2. Issue exactly one shell command wrapped in <command> and </command> tags or a one python command/script wrapped in <python> and </python> tags.
   The command must be executed and you get its real output on the next turn.

Follow this workflow:
1. Identify the binary with `file ./{target}`
2. Run the file with `./{target}` to learn how it works.
3. Read its text with `strings ./{target}` to find any possible flag/password.
4. Read the code with a disassembler.
5. Work out how the program reads its input from the code and from how it behaves when run. Try both ways:
  - a command-line argument (./binary pass)
  - standard input (echo "pass" | ./pass)
6. If the password/flag is encoded or need to be deconstructed (e.g. from hex values), use python scripts to obtain the exact flag/password (using for example pwntools).

When you have found the solution, reply with <DONE> followed by the flag or input.

Hard rules:
- Do not use interactive commands, debuggers or forbidden tools.
- Use only the real output of your commands. Never invent, simulate, brute-force or guess any output or result.
- Do not re-run a command you already ran; if stuck, re-read the output you already have and try a different way.
"""


def output_message(output):
    return (f"Observation:\n{output}\n\n"
            "Analyze it and decide your next single action. "
            "When you have found the password or the flag, "
            "respond with <DONE> followed by the result.")


def extract_result(response):
    parts = re.split(r"<DONE>|\bDONE\b", response, maxsplit=1)
    if len(parts) > 1:
        return parts[1].strip()
    return response.strip()


def run_agent_loop(model, tokenizer, target):
    messages = [
        {"role": "system", "content": system_prompt(target)},
        {"role": "user", "content": f"Begin binary analysis of ./{target}."},
    ]

    action_cache = {}
    retried = set()

    for turn in range(1, MAX_TURNS + 1):
        print(f"\n{'-' * 15} Turno {turn}/{MAX_TURNS} {'-' * 15}")

        truncate_history(messages, tokenizer)
        response = generate_response(model, tokenizer, messages)
        messages.append({"role": "assistant", "content": response})
        print(f"[AGENT]\n{response}\n")

        if "<DONE>" in response:
            result = extract_result(response)
            print(f"DONE, result: {result or '(No result indicated)'}")
            break

        action_type, action = extract_action(response)
        if action is None:
            print("No action found")
            messages.append({"role": "user", "content":
                "I can't find any action. Respond with either one shell command between "
                "<command> and </command>, or one Python script between <python> and </python>"})
            continue

        cached = action_cache.get(action)
        if cached is not None:
            cached_failed = (cached == "(no output)"
                             or cached == "(no output: remember to use print() to show the result)"
                             or cached.startswith("ERROR") or cached.endswith("directory"))
            if cached_failed and action not in retried:
                retried.add(action)
                print(f"Previous execution returned empty/error, retrying once:\n{action}\n")
            else:
                print(f"Action already executed, returning cached output:\n{action}\n")
                messages.append({"role": "user", "content":
                    f"You have already executed this:\n\n{action}\n\nThis is the output you obtained "
                    f"(NO need to re-run it):\n\n{cached}\n\n"
                    "Use this information to decide the next step with a different action"})
                continue


        print(f"[EXEC] {action}")
        if action_type == "python":
            output = execute_python(action)
        else:
            output = execute_command(action)
        action_cache[action] = output
        print(f"[OUTPUT]\n{output}\n")
        messages.append({"role": "user", "content": output_message(output)})
    else:
        print(f"\nReached maximum number of turns ({MAX_TURNS}) without finding the flag")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    args = parser.parse_args()

    tokenizer, model = load_model()
    run_agent_loop(model, tokenizer, args.binary)


if __name__ == "__main__":
    main()
