"""Testes do conversor do MultiClinSum2 com zips sintéticos."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import ada_llm.data.prepare_multiclinsum as pm
from ada_llm.data.data_clean import read_examples


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def convert(self, files: dict, *extra):
        zip_path = self.dir / "mcs.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        out = self.dir / "saida.xlsx"
        with redirect_stdout(io.StringIO()):
            pm.main([str(zip_path), str(out), *extra])
        return read_examples(out)

    def test_pairs_txt_folders_and_sum_suffix(self):
        examples = self.convert({
            "test_pt/fulltext/caso_1_pt.txt": "Paciente com febre.",
            "test_pt/summaries/caso_1_pt_sum.txt": "Febre.",
            "test_en/fulltext/case_2_en.txt": "Patient with cough.",
            "test_en/summaries/case_2_en_sum.txt": "Cough.",
            "test_en/fulltext/case_3_en.txt": "Sem resumo.",
        })
        self.assertEqual(len(examples), 2)
        pt = next(e for e in examples if e["Answer"] == "Febre.")
        self.assertEqual(pt["Question"], pm.INSTRUCAO_PADRAO.strip() + "\n\nPaciente com febre.")

    def test_lang_filter_and_empty_instruction(self):
        examples = self.convert({
            "pt/fulltext/a_pt.txt": "Caso A", "pt/summaries/a_pt_sum.txt": "Resumo A",
            "en/fulltext/b_en.txt": "Case B", "en/summaries/b_en_sum.txt": "Summary B",
        }, "--lang", "pt", "--instrucao", "")
        self.assertEqual(examples, [{"Question": "Caso A", "Answer": "Resumo A"}])

    def test_json_and_jsonl_records(self):
        examples = self.convert({
            "dados.json": json.dumps([{"id": 1, "fulltext": "Caso", "summary": "Resumo"}]),
            "dados.jsonl": json.dumps({"text": "Outro caso", "abstract": "Outro resumo"}) + "\n",
        }, "--instrucao", "")
        self.assertEqual({e["Answer"] for e in examples}, {"Resumo", "Outro resumo"})

    def test_nothing_found_fails(self):
        with self.assertRaises(SystemExit):
            self.convert({"leia.md": "nada"})


if __name__ == "__main__":
    unittest.main()
