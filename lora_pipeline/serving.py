import subprocess
import time


def run_command(command: str) -> None:
    subprocess.run(command, shell=True, check=True)


def install_ollama() -> None:
    run_command("curl https://ollama.ai/install.sh | sh")


def start_ollama_server() -> subprocess.Popen:
    process = subprocess.Popen(["ollama", "serve"])
    time.sleep(5)
    return process


def create_ollama_model(model_name: str) -> None:
    run_command(f"ollama create {model_name} -f ./Modelfile")


def pull_ollama_model(model_name: str) -> None:
    run_command(f"ollama pull {model_name}")


def list_ollama_models() -> None:
    run_command("ollama ls")


def run_ollama_model(model_name: str, prompt: str) -> None:
    run_command(f'ollama run {model_name} "{prompt}"')


def generate_with_ollama(model_name: str, prompt: str) -> None:
    run_command(
        f"""curl http://localhost:11434/api/generate -d '{{
  "model": "{model_name}",
  "prompt": "{prompt}",
  "stream": false
}}'"""
    )


def copy_ollama_model(source_model: str, target_model: str) -> None:
    run_command(f"ollama cp {source_model} {target_model}")


def push_ollama_model(model_name: str) -> None:
    run_command(f"ollama push {model_name}")
