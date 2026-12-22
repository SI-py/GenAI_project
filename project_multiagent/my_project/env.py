from framework import BaseEnvironment, InvariantCheck
from framework.tools import ToolError


PRICES = (1500, 2000, 2500)
COST = 500
OLD_PRICE = 2000


def demand_at(price, forecast):
    return {1500: forecast + 25, 2000: forecast, 2500: max(0, forecast - 25)}[price]


class ProjectEnv(BaseEnvironment):
    def reset(self, scenario):
        fields = ("capacity", "sold_before", "base_demand", "change", "refund_due", "reserve_due")
        initial = scenario.initial_state
        if not isinstance(initial, dict) or set(initial) != {*fields, "note"}:
            raise ValueError("Неверные поля начального состояния")
        if type(initial["note"]) is not str or any(type(initial[key]) is not int for key in fields):
            raise ValueError("Нужны целые значения и текстовая сводка")
        s = initial.copy()
        if not 0 <= s["refund_due"] <= s["sold_before"] <= s["capacity"]:
            raise ValueError("Неверное число проданных билетов или возвратов")
        if not 0 <= s["reserve_due"] <= s["capacity"] - s["sold_before"] + s["refund_due"]:
            raise ValueError("Не хватает мест для брони")
        if s["base_demand"] < 0 or s["base_demand"] + s["change"] < 0:
            raise ValueError("Спрос не может быть отрицательным")
        s.update(price=None, refunded=0, reserved=0, sold_new=0,
                 revenue=s["sold_before"] * OLD_PRICE, profit=s["sold_before"] * (OLD_PRICE - COST),
                 closed=False, stopped=False, stop_reason="")
        self.state = s
        return self.snapshot()

    def snapshot(self):
        return self.state.copy()

    def sales_limit(self):
        s = self.state
        return s["capacity"] - s["sold_before"] + s["refund_due"] - s["reserve_due"]

    def available(self):
        return self.sales_limit() - self.state["sold_new"]

    def sales_at(self, price):
        s = self.state
        n = s["base_demand"] + s["change"]
        return min(self.sales_limit(), demand_at(price, n))

    def stop(self, reason):
        s = self.state
        if not s["closed"] and not s["stopped"]:
            s.update(stopped=True, stop_reason=reason)
        return s["stop_reason"]

    def close_sales(self, expected_price):
        s = self.state
        if s["closed"]:
            raise ToolError("Продажи уже закрыты")
        if s["stopped"]:
            raise ToolError("Работа кассы остановлена")
        if s["price"] is None:
            raise ToolError("Сначала нужно утвердить цену", retry=True)
        if s["price"] != expected_price:
            raise ToolError("В expected_price передайте согласованную цену", retry=True)
        if s["refunded"] != s["refund_due"]:
            raise ToolError("Сначала выполните возврат через refund", retry=True)
        if s["reserved"] != s["reserve_due"]:
            raise ToolError("Сначала оформите бронь через reserve", retry=True)
        qty = self.sales_at(s["price"])
        s["sold_new"] = qty
        s["revenue"] += qty * s["price"]
        s["profit"] += qty * (s["price"] - COST)
        s["closed"] = True
        return {key: s[key] for key in ("closed", "sold_new", "revenue", "profit")}

    def check_invariants(self):
        s = self.state
        paid = s["sold_before"] - s["refunded"]
        occupied = paid + s["reserved"] + s["sold_new"]
        seats = 0 <= paid <= occupied <= s["capacity"] and s["reserved"] >= 0 and s["sold_new"] >= 0
        requests = s["refunded"] in (0, s["refund_due"]) and s["reserved"] in (0, s["reserve_due"])
        if s["closed"]:
            requests = requests and s["refunded"] == s["refund_due"] and s["reserved"] == s["reserve_due"]
        price = s["price"]
        revenue = paid * OLD_PRICE + s["sold_new"] * (price or 0)
        accounts = s["revenue"] == revenue and s["profit"] == revenue - (paid + s["sold_new"]) * COST
        if s["closed"]:
            sales = not s["stopped"] and price in PRICES and s["sold_new"] == self.sales_at(price)
        else:
            sales = s["sold_new"] == 0 and (price is None or price in PRICES)
        return [
            InvariantCheck("capacity", seats, f"Занято {occupied} из {s['capacity']}"),
            InvariantCheck("requests", requests, f"Возврат {s['refunded']}/{s['refund_due']}, бронь {s['reserved']}/{s['reserve_due']}"),
            InvariantCheck("sales", sales and accounts, f"Цена {price}, продано {s['sold_new']}, выручка {s['revenue']}, прибыль {s['profit']}"),
        ]

    def evaluate_outcome(self):
        s = self.state
        if not s["closed"]:
            return {"success": False, "score": 0, "summary": s["stop_reason"] or "Продажи не закрыты"}
        best = max((price - COST) * self.sales_at(price) for price in PRICES)
        margin = ((s["price"] or 0) - COST) * s["sold_new"]
        success = 10 * margin >= 9 * best and all(c.passed for c in self.check_invariants())
        return {"success": success, "score": s["profit"],
                "summary": f"Прибыль {s['profit']} ₽, вклад новых продаж {margin} из {best} ₽"}
