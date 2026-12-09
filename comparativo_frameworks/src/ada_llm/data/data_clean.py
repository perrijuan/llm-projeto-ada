"""Leitura do Excel e preparação das conversas no template nativo do Qwen."""

from functools import partial
from pathlib import Path


def clean_text(text: str | None) -> str:
    """Remove espaços externos sem alterar parágrafos da pergunta ou resposta."""
    return text.strip() if isinstance(text, str) else ""


def read_examples(dataset_path: Path) -> list[dict[str, str]]:
    from openpyxl import load_workbook

    workbook = load_workbook(dataset_path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        headers = next(rows, ())
        if "question" not in headers or "answer" not in headers:
            raise ValueError("A primeira aba deve conter as colunas 'question' e 'answer'.")

        question_index = headers.index("question")
        answer_index = headers.index("answer")
        examples = []
        for row in rows:
            question = clean_text(row[question_index])
            answer = clean_text(row[answer_index])
            if question and answer:
                examples.append({"Question": question, "Answer": answer})
        return examples
    finally:
        workbook.close()


def load_data(dataset_path: Path, eval_ratio: float, seed: int):
    """Usa todos os pares preenchidos e calcula a divisão pelo tamanho real."""
    if not 0 < eval_ratio < 1:
        raise ValueError("eval_ratio deve ser maior que 0 e menor que 1.")

    from datasets import Dataset

    examples = read_examples(dataset_path)
    if len(examples) < 2:
        raise ValueError("São necessários pelo menos dois pares de pergunta e resposta.")

    dataset = Dataset.from_list(examples)
    eval_size = min(len(dataset) - 1, max(1, round(len(dataset) * eval_ratio)))
    split = dataset.train_test_split(test_size=eval_size, seed=seed)
    return split["train"], split["test"]


def make_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": clean_text(question)}]


def format_example(example: dict, tokenizer) -> dict[str, str]:
    messages = make_messages(example["Question"])
    messages.append({"role": "assistant", "content": example["Answer"]})
    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    }


def format_dataset(dataset, tokenizer):
    return dataset.map(
        partial(format_example, tokenizer=tokenizer),
        remove_columns=dataset.column_names,
    )
