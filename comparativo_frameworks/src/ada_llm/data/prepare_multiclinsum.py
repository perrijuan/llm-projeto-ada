#!/usr/bin/env python3
"""Converte o zip do MultiClinSum2 para o .xlsx do projeto (colunas question e answer).

Uso (rode na máquina que tem o zip; o script não baixa nada):
    python -m ada_llm.data.prepare_multiclinsum multiclinsum2_test_set_with_summaries.zip dataset/multiclinsum2.xlsx
    python -m ada_llm.data.prepare_multiclinsum arquivo.zip dataset/mcs2_pt.xlsx --lang pt
    python -m ada_llm.data.prepare_multiclinsum arquivo.zip dataset/mcs2.xlsx --instrucao ""

Formatos aceitos dentro do zip (detectados sozinhos):
  - Pares .txt: o caso em uma pasta `fulltext` (ou similar) e o resumo em uma pasta
    `summaries` (ou com sufixo `_sum`), casados pelo nome do arquivo.
  - .json / .jsonl / .csv com um campo de texto (fulltext, text, document, case)
    e um de resumo (summary, summaries, abstract).

question = instrução + caso clínico; answer = resumo de referência.
Também grava as colunas id, lang e origem (o data_clean.py lê só question e answer).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

INSTRUCAO_PADRAO = "Resuma o seguinte caso clínico:\n\n"
TEXT_KEYS = ("fulltext", "full_text", "text", "document", "case", "case_report", "source")
SUMMARY_KEYS = ("summary", "summaries", "abstract", "target", "reference")
_SUM_SUFFIX = re.compile(r"[_-](sum|summary|summaries)$", re.IGNORECASE)
_LANG = re.compile(r"(?:^|[_\-/])(en|es|fr|pt|it|de|ca|nl|sv|cs|no)(?:$|[_\-/.])", re.IGNORECASE)


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def guess_lang(path: str) -> str:
    match = _LANG.search(PurePosixPath(path).as_posix().lower())
    return match.group(1) if match else ""


def _is_summary_path(path: PurePosixPath) -> bool:
    parts = [p.lower() for p in path.parts[:-1]]
    return any("summ" in p or p in ("sum", "sums", "target", "targets") for p in parts) \
        or bool(_SUM_SUFFIX.search(path.stem))


def _pair_key(path: PurePosixPath) -> str:
    return _SUM_SUFFIX.sub("", path.stem).lower()


def _pick(record: dict, keys) -> str | None:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        value = lowered.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _records_from_table(name: str, text: str):
    suffix = PurePosixPath(name).suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return [r for r in data if isinstance(r, dict)]
    return list(csv.DictReader(io.StringIO(text)))


def read_zip(zip_path: Path) -> list[dict]:
    rows, texts, summaries = [], {}, {}
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename
            path = PurePosixPath(name)
            if info.is_dir() or path.name.startswith(".") or "__MACOSX" in path.parts:
                continue
            suffix = path.suffix.lower()
            if suffix == ".zip":
                nested = Path(zip_path.parent / f".tmp_{path.name}")
                nested.write_bytes(archive.read(name))
                try:
                    rows.extend(read_zip(nested))
                finally:
                    nested.unlink(missing_ok=True)
            elif suffix == ".txt":
                bucket = summaries if _is_summary_path(path) else texts
                bucket[(guess_lang(name), _pair_key(path))] = (name, _decode(archive.read(name)))
            elif suffix in (".json", ".jsonl", ".csv"):
                for i, record in enumerate(_records_from_table(name, _decode(archive.read(name)))):
                    case, summary = _pick(record, TEXT_KEYS), _pick(record, SUMMARY_KEYS)
                    if case and summary:
                        rows.append({"id": str(record.get("id", f"{path.stem}_{i}")),
                                     "lang": str(record.get("lang") or record.get("language") or guess_lang(name)),
                                     "case": case, "summary": summary, "origem": name})
    for key in sorted(texts.keys() & summaries.keys()):
        (text_name, case), (_, summary) = texts[key], summaries[key]
        rows.append({"id": key[1], "lang": key[0], "case": case, "summary": summary, "origem": text_name})
    unpaired = len(texts.keys() ^ summaries.keys())
    if unpaired:
        print(f"Aviso: {unpaired} arquivos .txt sem par (caso sem resumo ou resumo sem caso) foram ignorados.")
    return rows


def to_examples(rows: list[dict], instrucao: str, lang: str | None) -> list[dict]:
    examples, seen = [], set()
    for row in rows:
        if lang and row["lang"].lower() != lang.lower():
            continue
        case, summary = row["case"].strip(), row["summary"].strip()
        if not case or not summary or (case, summary) in seen:
            continue
        seen.add((case, summary))
        examples.append({"question": f"{instrucao}{case}", "answer": summary,
                         "id": row["id"], "lang": row["lang"], "origem": row["origem"]})
    return examples


def write_xlsx(examples: list[dict], output: Path) -> None:
    from openpyxl import Workbook

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("dados")
    columns = ["question", "answer", "id", "lang", "origem"]
    sheet.append(columns)
    for example in examples:
        sheet.append([example[c] for c in columns])
    workbook.save(output)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip", type=Path, help="Zip do MultiClinSum2 (já baixado).")
    parser.add_argument("saida", type=Path, help="Arquivo .xlsx a gerar, por exemplo dataset/multiclinsum2.xlsx.")
    parser.add_argument("--lang", help="Mantém só um idioma (en, es, fr, pt...). Padrão: todos.")
    parser.add_argument("--instrucao", default=INSTRUCAO_PADRAO, help="Texto antes do caso. Use \"\" para nenhum.")
    args = parser.parse_args(argv)
    if not args.zip.is_file():
        parser.error(f"Zip não encontrado: {args.zip}")
    if args.saida.suffix.lower() != ".xlsx":
        parser.error("A saída deve terminar em .xlsx.")
    rows = read_zip(args.zip)
    examples = to_examples(rows, args.instrucao, args.lang)
    if not examples:
        raise SystemExit("Nenhum par caso/resumo encontrado. Confira a estrutura do zip com `unzip -l`.")
    write_xlsx(examples, args.saida)
    langs = {}
    for example in examples:
        langs[example["lang"] or "?"] = langs.get(example["lang"] or "?", 0) + 1
    print(f"{len(examples)} pares gravados em {args.saida} (por idioma: {langs}).")


if __name__ == "__main__":
    main()
