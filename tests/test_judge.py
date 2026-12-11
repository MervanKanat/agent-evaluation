from agent_eval import Case, Trajectory, Usage
from agent_eval.graders import RubricJudge


class FakeModel:
    name = "fake"

    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.prompts = []

    def complete_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        crit = [{"criterion": f"c{i}", "reasoning": "r", "passed": p} for i, p in enumerate(self.verdicts)]
        return {"criteria": crit, "summary": "ok"}, Usage(10, 5, 0.001)


def test_judge_combines_global_and_case_rubric():
    model = FakeModel([True, False])
    judge = RubricJudge(criteria=["global"], model=model)
    score = judge(Case("c", "q", expected={"rubric": ["specific"], "reference": "42"}), Trajectory(output="41"))
    assert score.value == 0.5 and not score.passed
    assert "global" in model.prompts[0] and "specific" in model.prompts[0] and "42" in model.prompts[0]
    assert score.details["judge_cost_usd"] == 0.001


def test_judge_skips_without_rubric():
    assert RubricJudge(model=FakeModel([])) (Case("c", "q"), Trajectory()) is None
