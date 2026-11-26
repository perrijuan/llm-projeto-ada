"""Testa o estudo Optuna guiado pelo LLM as a Judge, sem GPU e sem Ollama."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from llm_ada.avaliacao.llm_judge import JudgeError, LLMJudge
from llm_ada.hpo import optuna as base
from llm_ada.hpo import optuna_judge as oj

try:
    base.import_optuna()
    import mlflow  # noqa: F401
    HPO_AVAILABLE = True
except ImportError:
    HPO_AVAILABLE = False


class FakeOllama:
    """Dá nota = número escrito na resposta; 'quebra' simula o Ollama falhando."""
    def __init__(self):
        self.unloads = 0

    def chat(self, model, messages, format, options=None):
        assert options == {"temperature": 0, "seed": 42}
        text = messages[1]["content"].split("Resposta Candidata: ")[1].split("\n")[0]
        if "quebra" in text:
            raise ConnectionError("ollama fora do ar")
        return {"message": {"content": json.dumps({"nota": int(text.split()[-1]), "justificativa": "ok"})}}

    def generate(self, model, prompt, keep_alive):
        self.unloads += 1


class JudgeTests(unittest.TestCase):
    def test_strict_score_raises_instead_of_zero(self):
        judge = LLMJudge(options=oj.OPCOES_DETERMINISTICAS, client=FakeOllama())
        row = {"question": "q", "reference": "r", "prediction": "resposta quebra"}
        self.assertEqual(judge.avaliar_pergunta(row)["llm_score"], 0)  # comportamento do eval.py
        with self.assertRaises(JudgeError):
            judge.nota(row)
        self.assertEqual(judge.nota(dict(row, prediction="nota 7"))["llm_score"], 7)

    def test_hpo_questions_are_the_last_of_validation(self):
        self.assertEqual(oj.judge_question_indices(1000, 3), [997, 998, 999])


@unittest.skipUnless(HPO_AVAILABLE, "Instale requirements-hpo.txt para testar a integração.")
class JudgeStudyTests(unittest.TestCase):
    def test_ask_tell_study_maximizes_judge_and_fails_broken_trial(self):
        optuna = base.import_optuna()
        fake = FakeOllama()
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:  # SQLite fica aberto no Windows
            output = Path(directory)
            dataset = output / "dataset.xlsx"
            dataset.write_bytes(b"dataset sintetico")
            self.enterContext(patch.object(base, "DATASET_PATH", dataset))
            calls = []

            def step(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                trial_dir = Path(config["output_dir"])
                calls.append(command[-2])
                if command[-2] == "--worker":
                    base.write_json(trial_dir / "result.json", {"final_eval_loss": 1.5})
                else:  # --generate
                    n = len([c for c in calls if c == "--generate"])
                    nota = 9 if config["params"]["learning_rate"] > 1e-4 else 4
                    pred = "resposta quebra" if n == 2 else f"nota {nota}"
                    lines = [json.dumps({"question": "q", "reference": "r", "prediction": pred})] * 3
                    (trial_dir / "predictions.jsonl").write_text("\n".join(lines))
                return SimpleNamespace(returncode=0)

            argv = ["--output-dir", str(output), "--study-name", "judge", "--experiment-name", "t", "--n-trials", "3"]
            with patch.object(oj.subprocess, "run", side_effect=step), \
                 patch.object(LLMJudge, "client", fake):
                oj.main(argv)
            study = optuna.load_study(study_name="judge", storage=f"sqlite:///{(output / 'optuna.db').as_posix()}")
            states = [t.state for t in study.trials]
            self.assertEqual(states[1], optuna.trial.TrialState.FAIL)  # juiz falhou -> FAIL, não 0
            self.assertEqual(study.direction, optuna.study.StudyDirection.MAXIMIZE)
            self.assertEqual(study.trials[0].params, base.BASELINE)
            self.assertEqual(study.trials[0].user_attrs["final_eval_loss"], 1.5)
            best = json.loads((output / "judge" / "best_params.json").read_text())
            self.assertEqual(best[oj.OBJECTIVE], study.best_value)
            self.assertIn("final_eval_loss", (output / "judge" / "trials.csv").read_text(encoding="utf-8-sig"))
            self.assertTrue((output / "judge" / "trial_0000" / "judgments.jsonl").is_file())
            self.assertEqual(fake.unloads, 3)  # VRAM do juiz liberada após cada trial


if __name__ == "__main__":
    unittest.main()
