"""Local unit tests verifying prompts, SQLite sandbox, GRPO rewards, data prep, eval, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from src.cot_and_bird import (
    format_gretel_cot_record,
    format_synsql_record,
    prepare_bird_eval_records,
    summarize_by_difficulty,
)
from src.data_prep import is_hard_sql, prepare_records
from src.evaluate import evaluate_predictions, format_markdown_report
from src.inference_scaling import (
    apply_execution_self_repair,
    select_best_candidate_by_execution,
)
from src.preference_data import build_preference_dataset, mine_preference_pair
from src.prompts import build_chat_messages, build_repair_messages, check_format, extract_sql, extract_thinking
from src.rewards import (
    compute_detailed_rewards,
    format_reward_func,
    length_and_repetition_penalty_func,
    sql_execution_reward_func,
    sql_syntax_reward_func,
    strict_binary_rlvr_reward_func,
)
from src.sql_executor import (
    check_sql_equivalence,
    execute_sql_readonly,
    extract_sqlite_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _create_test_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE students (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            major TEXT NOT NULL,
            gpa REAL NOT NULL
        );
        INSERT INTO students VALUES
            (1, 'Alice', 'CS', 3.9),
            (2, 'Bob', 'CS', 3.5),
            (3, 'Carol', 'Math', 3.8);
        """
    )
    conn.commit()
    conn.close()


class TestCorePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.db_dir = self.root / "database"
        self.db_path = self.db_dir / "school" / "school.sqlite"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        _create_test_db(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_prompts_and_parser(self) -> None:
        resp = "<think>\nFilter CS students and count them.\n</think>\n<sql>\nSELECT COUNT(*) FROM students WHERE major = 'CS';\n</sql>"
        self.assertEqual(extract_sql(resp), "SELECT COUNT(*) FROM students WHERE major = 'CS'")
        self.assertIn("Filter CS", extract_thinking(resp) or "")
        self.assertTrue(check_format(resp)["strict"])

        fenced = "Sure, here it is:\n```sql\nSELECT name FROM students;\n```"
        self.assertEqual(extract_sql(fenced), "SELECT name FROM students")
        self.assertFalse(check_format(fenced)["strict"])

        msgs = build_chat_messages("How many students?", "CREATE TABLE students (id INT);", db_id="school")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")

    def test_sqlite_sandbox_and_equivalence(self) -> None:
        # Read-only execution succeeds
        res = execute_sql_readonly(self.db_path, "SELECT name FROM students WHERE major = 'CS'")
        self.assertTrue(res.success)
        self.assertEqual(len(res.rows), 2)

        # Mutating SQL is blocked before hitting DB
        bad = execute_sql_readonly(self.db_path, "DROP TABLE students")
        self.assertFalse(bad.success)
        self.assertEqual(bad.error_category, "forbidden_or_empty")

        # Schema hallucination is categorized accurately
        halluc = execute_sql_readonly(self.db_path, "SELECT salary FROM students")
        self.assertFalse(halluc.success)
        self.assertEqual(halluc.error_category, "schema_hallucination")

        # Order-agnostic equivalence when gold has no ORDER BY
        eq = check_sql_equivalence(
            self.db_path,
            pred_sql="SELECT name FROM students WHERE major = 'CS' ORDER BY name DESC",
            gold_sql="SELECT name FROM students WHERE major = 'CS'",
        )
        self.assertTrue(eq["execution_match"])

        # Order-sensitive equivalence when gold has ORDER BY
        neq = check_sql_equivalence(
            self.db_path,
            pred_sql="SELECT name FROM students ORDER BY gpa ASC",
            gold_sql="SELECT name FROM students ORDER BY gpa DESC",
        )
        self.assertFalse(neq["execution_match"])

        # Schema extraction works cleanly
        ddl = extract_sqlite_schema(self.db_path, include_sample_rows=1)
        self.assertIn("CREATE TABLE students", ddl)
        self.assertIn("Alice", ddl)

    def test_verifiable_grpo_rewards(self) -> None:
        gold = "SELECT COUNT(*) FROM students WHERE major = 'CS'"
        good_resp = (
            "<think>\nCount rows in students where major is CS.\n</think>\n"
            "<sql>\nSELECT COUNT(id) FROM students WHERE major = 'CS'\n</sql>"
        )
        wrong_resp = (
            "<think>\nCount everyone.\n</think>\n"
            "<sql>\nSELECT COUNT(*) FROM students\n</sql>"
        )
        broken_resp = "DROP TABLE students;"
        halluc_resp = "<think>\nGuess column.\n</think>\n<sql>\nSELECT nonexistent_col FROM students\n</sql>"

        # Conversational TRL format support
        completions = [
            [{"role": "assistant", "content": good_resp}],
            [{"role": "assistant", "content": wrong_resp}],
            [{"role": "assistant", "content": broken_resp}],
            [{"role": "assistant", "content": halluc_resp}],
        ]
        paths = [str(self.db_path)] * 4
        golds = [gold] * 4

        r_fmt = format_reward_func(completions)
        r_syn = sql_syntax_reward_func(completions, db_path=paths)
        r_ex = sql_execution_reward_func(completions, db_path=paths, gold_sql=golds)
        r_len = length_and_repetition_penalty_func(completions)

        self.assertEqual(r_fmt, [0.1, 0.1, 0.0, 0.1])
        self.assertEqual(r_syn, [0.1, 0.1, -0.1, -0.15])
        # wrong_resp returns 1 col non-empty (matching gold shape) -> +0.15 dense shaping bonus
        self.assertEqual(r_ex, [2.0, 0.15, 0.0, 0.0])
        self.assertEqual(r_len, [0.0, 0.0, 0.0, 0.0])

        detail = compute_detailed_rewards(good_resp, str(self.db_path), gold)
        self.assertEqual(detail["total"], 2.2)

        # Repetition / overthinking triggers negative penalty
        looping = "<think>" + ("check table students again " * 80) + "</think><sql>SELECT 1</sql>"
        self.assertLess(length_and_repetition_penalty_func([looping])[0], 0.0)

    def test_hard_sql_curriculum_and_test_time_scaling(self) -> None:
        self.assertFalse(is_hard_sql("SELECT name FROM students WHERE gpa > 3.5"))
        self.assertTrue(is_hard_sql("SELECT major, COUNT(*) FROM students GROUP BY major"))
        self.assertTrue(is_hard_sql("SELECT a.name FROM a JOIN b ON a.id = b.id"))
        self.assertTrue(is_hard_sql("SELECT name FROM students WHERE gpa > (SELECT AVG(gpa) FROM students)"))

        # Best-of-N Execution Voting picks consensus executable query over hallucinated & minority queries
        candidates = [
            "<think>bad</think><sql>SELECT bad_col FROM students</sql>",
            "<think>empty</think><sql>SELECT name FROM students WHERE major = 'Biology'</sql>",
            "<think>v1</think><sql>SELECT name FROM students WHERE major = 'CS'</sql>",
            "<think>v2</think><sql>SELECT name FROM students WHERE major = 'CS' ORDER BY name DESC</sql>",
            "<think>minority</think><sql>SELECT name FROM students WHERE major = 'Math'</sql>",
        ]
        sel = select_best_candidate_by_execution(candidates, self.db_path)
        self.assertTrue(sel["executable"])
        self.assertEqual(sel["vote_count"], 2)
        self.assertIn("major = 'CS'", sel["best_sql"])

        # 1-Turn Execution-Feedback Self-Repair recovers from schema hallucination
        bad_sel = select_best_candidate_by_execution([candidates[0]], self.db_path)
        self.assertFalse(bad_sel["executable"])
        base_prompt = build_chat_messages("List CS students", "CREATE TABLE students (id INT, name TEXT, major TEXT);")

        def mock_repair_llm(msgs: list[dict[str, str]]) -> str:
            self.assertIn("no such column", msgs[-1]["content"].lower())
            return "<think>Fixed column name to name.</think>\n<sql>SELECT name FROM students WHERE major = 'CS'</sql>"

        repaired = apply_execution_self_repair(
            base_prompt=base_prompt,
            initial_selection=bad_sel,
            db_path=self.db_path,
            generate_fn=mock_repair_llm,
            max_repairs=1,
        )
        self.assertTrue(repaired["executable"])
        self.assertTrue(repaired["repaired"])
        self.assertEqual(repaired["repair_attempts"], 1)

    def test_data_prep_and_evaluation(self) -> None:
        raw = [
            {"db_id": "school", "question": "How many CS students?", "query": "SELECT COUNT(*) FROM students WHERE major = 'CS'"},
            {"db_id": "school", "question": "Bad gold query", "query": "SELECT non_existent_col FROM students"},
            {"db_id": "missing_db", "question": "Missing DB", "query": "SELECT 1"},
        ]
        records, stats = prepare_records(raw, db_dir=self.db_dir, verify_gold_execution=True)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["skipped_invalid_gold_sql"], 1)
        self.assertEqual(stats["skipped_missing_db"], 1)
        self.assertEqual(len(records), 1)

        preds = [
            {
                "id": 0,
                "db_id": "school",
                "db_path": str(self.db_path),
                "question": "How many CS students?",
                "gold_sql": "SELECT COUNT(*) FROM students WHERE major = 'CS'",
                "raw_response": "<think>Count CS rows.</think>\n<sql>SELECT COUNT(*) FROM students WHERE major = 'CS'</sql>",
            },
            {
                "id": 1,
                "db_id": "school",
                "db_path": str(self.db_path),
                "question": "Highest GPA?",
                "gold_sql": "SELECT MAX(gpa) FROM students",
                "raw_response": "<think>Hallucinate column.</think>\n<sql>SELECT MAX(score) FROM students</sql>",
            },
        ]
        summary, details = evaluate_predictions(preds)
        self.assertEqual(summary["total_evaluated"], 2)
        self.assertEqual(summary["execution_accuracy_pct"], 50.0)
        self.assertEqual(summary["executable_rate_pct"], 50.0)
        self.assertEqual(summary["strict_format_rate_pct"], 100.0)
        self.assertEqual(summary["error_taxonomy"]["schema_hallucination"], 1)
        self.assertEqual(len(details), 2)

        md = format_markdown_report(summary, model_label="Test Model")
        self.assertIn("50.00%", md)

    def test_strict_binary_rlvr_and_preference_mining(self) -> None:
        gold = "SELECT COUNT(*) FROM students WHERE major = 'CS'"
        strict_good = "<think>Filter CS major.</think>\n<sql>SELECT COUNT(*) FROM students WHERE major = 'CS'</sql>"
        no_think_good = "<sql>SELECT COUNT(*) FROM students WHERE major = 'CS'</sql>"
        wrong_logic = "<think>All rows.</think>\n<sql>SELECT COUNT(*) FROM students</sql>"
        halluc = "<think>Bad col.</think>\n<sql>SELECT COUNT(bad_col) FROM students</sql>"

        scores = strict_binary_rlvr_reward_func(
            [strict_good, no_think_good, wrong_logic, halluc],
            db_path=[str(self.db_path)] * 4,
            gold_sql=[gold] * 4,
        )
        # Only strict_good gets +1.0; skipping <think> or wrong SQL gets 0.0
        self.assertEqual(scores, [1.0, 0.0, 0.0, 0.0])

        # Hard-negative mining prioritizes schema_hallucination over wrong_result
        prompt = build_chat_messages("How many CS students?", "CREATE TABLE students (id INT, major TEXT);")
        pair = mine_preference_pair(
            prompt_messages=prompt,
            candidates=[strict_good, wrong_logic, halluc],
            db_path=self.db_path,
            gold_sql=gold,
        )
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual(pair["chosen_source"], "on_policy")
        self.assertEqual(pair["rejected_category"], "schema_hallucination")
        self.assertEqual(pair["chosen"], strict_good)
        self.assertEqual(pair["rejected"], halluc)

        # Gold fallback works when all rollouts fail
        pairs, stats = build_preference_dataset(
            [
                {
                    "id": 1,
                    "db_id": "school",
                    "db_path": str(self.db_path),
                    "gold_sql": gold,
                    "prompt": prompt,
                    "candidates": [wrong_logic],
                    "fallback_chosen": strict_good,
                },
                {
                    "id": 2,
                    "db_id": "school",
                    "db_path": str(self.db_path),
                    "gold_sql": gold,
                    "prompt": prompt,
                    "candidates": [strict_good],  # All pass -> skipped (no negative)
                },
            ],
            allow_gold_fallback=True,
        )
        self.assertEqual(stats["pairs_mined"], 1)
        self.assertEqual(pairs[0]["chosen_source"], "gold_fallback")

    def test_synsql_true_cot_and_bird_eval(self) -> None:
        raw_syn = {
            "db_id": "hr_db",
            "schema": "CREATE TABLE employees (id INT, dept TEXT, salary REAL);",
            "question": "Find average salary per department where average exceeds 10000.",
            "external_knowledge": "salary is measured in USD per month",
            "cot": (
                "Step 1: Inspect table `employees` with columns `dept` and `salary`. "
                "Step 2: Group by `dept`, compute AVG(salary), and filter groups using HAVING AVG(salary) > 10000."
            ),
            "sql": "```sql\nSELECT dept, AVG(salary) FROM employees GROUP BY dept HAVING AVG(salary) > 10000;\n```",
        }
        rec = format_synsql_record(raw_syn, idx=7)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertTrue(rec["is_hard"])
        self.assertIn("External Knowledge / Business Rules", rec["messages"][1]["content"])
        self.assertIn("Step 1:", rec["messages"][2]["content"])
        self.assertIn("<sql>\nSELECT dept, AVG(salary)", rec["messages"][2]["content"])

        # Gretel lightweight Parquet True-CoT formatter filters out write SQL and formats SELECT cleanly
        gretel_ok = format_gretel_cot_record(
            {
                "id": 42,
                "domain": "healthcare",
                "sql_complexity": "aggregation",
                "sql_task_type": "analytics and reporting",
                "sql_context": "CREATE TABLE visits (id INT, dept TEXT, cost REAL);",
                "sql_prompt": "Total visit cost per department",
                "sql": "SELECT dept, SUM(cost) FROM visits GROUP BY dept;",
                "sql_explanation": "Group the visits table by dept and sum the cost column for each department.",
            }
        )
        self.assertIsNotNone(gretel_ok)
        assert gretel_ok is not None
        self.assertTrue(gretel_ok["is_hard"])
        self.assertIn("Domain: healthcare", gretel_ok["messages"][2]["content"])

        gretel_write = format_gretel_cot_record(
            {
                "id": 43,
                "domain": "healthcare",
                "sql_task_type": "data manipulation",
                "sql_context": "CREATE TABLE visits (id INT);",
                "sql_prompt": "Delete all visits",
                "sql": "DELETE FROM visits;",
                "sql_explanation": "This deletes all rows from the visits table permanently.",
            }
        )
        self.assertIsNone(gretel_write)

        # BIRD Mini-Dev preparation + difficulty breakdown
        raw_bird = [
            {
                "question_id": 10,
                "db_id": "school",
                "question": "How many CS students?",
                "evidence": "CS stands for Computer Science",
                "SQL": "SELECT COUNT(*) FROM students WHERE major = 'CS'",
                "difficulty": "simple",
            },
            {
                "question_id": 11,
                "db_id": "school",
                "question": "Average GPA per major",
                "evidence": "",
                "SQL": "SELECT major, AVG(gpa) FROM students GROUP BY major",
                "difficulty": "challenging",
            },
        ]
        bird_recs, bird_stats = prepare_bird_eval_records(raw_bird, db_dir=self.db_dir, verify_gold_execution=True)
        self.assertEqual(bird_stats["kept"], 2)
        self.assertIn("CS stands for Computer Science", bird_recs[0]["prompt"][1]["content"])

        diff_map = {r["id"]: r["difficulty"] for r in bird_recs}
        details = [
            {"id": 10, "execution_match": True, "pred_executable": True},
            {"id": 11, "execution_match": False, "pred_executable": True},
        ]
        by_diff = summarize_by_difficulty(details, diff_map)
        self.assertEqual(by_diff["simple"]["ex_pct"], 100.0)
        self.assertEqual(by_diff["challenging"]["ex_pct"], 0.0)

    def test_notebooks_are_valid_json(self) -> None:
        nb_dir = PROJECT_ROOT / "notebooks"
        nb_files = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(len(nb_files), 7)
        for nb_path in nb_files:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            self.assertGreater(len(data["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
