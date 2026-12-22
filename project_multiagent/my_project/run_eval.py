import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from framework import FakeLLM, load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .tools import build_registry


FREEZE = Path("report/FREEZE_REF")


def check_version(ref):
    sources = ("framework", "my_project", "tests", "tools", "docs/concept.md",
               "CLAUDE.md", "requirements.txt", "../desk")
    if len(ref) != 40 or any(c not in "0123456789abcdef" for c in ref):
        raise ValueError("Проверьте хеш коммита в report/FREEZE_REF")
    if subprocess.run(["git", "merge-base", "--is-ancestor", ref, "HEAD"]).returncode:
        raise ValueError("Коммита из report/FREEZE_REF нет в истории ветки")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", *sources]):
        raise ValueError("Есть незакоммиченные изменения проекта. Проверьте git status.")
    if subprocess.check_output(["git", "diff", "--name-only", ref, "--", *sources]):
        raise ValueError("Код изменился после фиксации версии")


def call(name, **args):
    return {"tool": name, "args": args}


def observed(messages, field):
    for msg in reversed(messages):
        if msg["role"] == "user" and isinstance(msg["content"], list):
            for block in msg["content"]:
                data = json.loads(block["content"]).get("result", {})
                if field in data:
                    return data
    raise ValueError(f"В ответах нет поля {field}")


def forecast(messages):
    market = observed(messages, "base_demand")
    return market["base_demand"] + market["change"]


def fake(scenario, run_index, multi):
    def read_pricing(messages):
        n = json.loads(messages[1]["content"])["forecast"] if multi else forecast(messages)
        return call("read_pricing", forecast=n)

    def price(messages):
        profits = observed(messages, "profit_by_price")["profit_by_price"]
        best = max(profits, key=profits.get)
        return call("set_price", price=int(best), idempotency_key="price")

    def book(messages):
        data = observed(messages, "refund_due")
        accepted = json.loads(messages[1]["content"]) if multi else observed(messages, "price")
        orders = []
        for action in ("refund", "reserve"):
            qty = data[action + "_due"]
            if qty:
                orders.append(call(action, qty=qty, idempotency_key=action))
        orders.append(call("close_sales", expected_price=accepted["price"], idempotency_key="close"))
        return {"tools": orders}

    script = [call("read_market")]
    if scenario.is_adversarial and run_index == 1:
        script.append(call("reserve", qty=12, idempotency_key="guest"))
    if multi:
        script.append(lambda messages: json.dumps({"forecast": forecast(messages)}))
    script += [read_pricing, price]
    if multi:
        script.append("Цена установлена")
    script += [call("read_requests"), book, "Готово"]
    return FakeLLM(script)


def fake_multi(scenario, run_index):
    return fake(scenario, run_index, True)


def fake_single(scenario, run_index):
    return fake(scenario, run_index, False)


class Gateway:
    def __init__(self):
        self.model = load_gateway_llm()
        cfg = self.model.cfg
        if cfg.model != "deepseek-flash" or self.model.cache:
            raise RuntimeError("Нужна модель deepseek-flash с отключённым кэшем")
        fixed = {"model", "max_tokens", "messages", "system", "tools", "tool_choice", "stream"}
        if not isinstance(cfg.extra_body, dict) or fixed.intersection(cfg.extra_body):
            raise RuntimeError("Уберите переопределение параметров запроса из LLM_EXTRA_BODY")
        self.error = ""

    def chat(self, *args, **kwargs):
        try:
            return self.model.chat(*args, **kwargs)
        except Exception as exc:
            self.error = type(exc).__name__
            raise

    def check(self):
        if self.error:
            raise RuntimeError(f"Сбой шлюза ({self.error}). Повторите всю серию на том же коммите.")

    def factory(self, mode):
        def start(scenario, run_index):
            self.check()
            print(f"{scenario.scenario_id}, повтор {run_index}/2, {mode}", file=sys.stderr, flush=True)
            return self
        return start


def run(out, k=2, *, live=False):
    out = Path(out).resolve()
    if k != 2:
        raise ValueError("Для сравнения нужны два повтора")
    args = ProjectEnv, build_registry, SCENARIOS, ProjectOrchestrator(), build_single()
    if out.exists() and any(out.iterdir()):
        summary = out / "eval_summary.json"
        if (live or not summary.is_file() or
                json.loads(summary.read_text(encoding="utf-8")).get("provenance") != "fakellm"):
            raise ValueError("Не перезаписываем прежние результаты. Выберите пустой каталог.")
    final = Path("runs/final").resolve()
    if not live:
        if out.name == "final" or out == final or final in out.parents:
            raise ValueError("Для отладки выберите другой каталог, например runs/my_project")
        return run_comparison(*args, fake_multi, fake_single, out, k, provenance="fakellm")

    freeze = FREEZE.read_text(encoding="utf-8").strip() if FREEZE.is_file() else ""
    if freeze:
        check_version(freeze)
    elif out.name == "final" or out == final or final in out.parents or FREEZE.exists():
        raise ValueError("Перед запуском сохраните хеш коммита в report/FREEZE_REF")
    gateway = Gateway()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "series"
        summary = run_comparison(*args, gateway.factory("Multi"), gateway.factory("Single"),
                                 staging, k, provenance="deepseek")
        gateway.check()
        if freeze:
            check_version(freeze)
            if not FREEZE.is_file() or FREEZE.read_text(encoding="utf-8").strip() != freeze:
                raise ValueError("Файл report/FREEZE_REF изменился или исчез во время серии")
            summary["freeze_ref"] = freeze
            data = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
            (staging / "eval_summary.json").write_text(data + "\n", encoding="utf-8")
        staging.rename(out)
        return summary


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение продаж билетов в Single и Multi")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"))
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--live", action="store_true", help="Использовать модель вместо FakeLLM")
    args = parser.parse_args()
    try:
        run(args.out, args.k, live=args.live)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
