from pydantic import BaseModel, ConfigDict, Field

from framework import DANGEROUS, READ, WRITE, Registry
from .env import COST, OLD_PRICE, PRICES, demand_at


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WriteArgs(EmptyArgs):
    idempotency_key: str = Field(min_length=1)


class PriceArgs(WriteArgs):
    price: int


class PricingArgs(EmptyArgs):
    forecast: int = Field(ge=0)


class QuantityArgs(WriteArgs):
    qty: int = Field(gt=0)


class CloseArgs(WriteArgs):
    expected_price: int


def approve_action(tool, args, ctx):
    s = ctx.env.state
    if (ctx.trace_id, tool.name, args.idempotency_key) in ctx.idempotency_cache:
        return True, ""
    if s["closed"] or s["stopped"]:
        return False, "Эпизод завершён"
    if tool.name == "set_price":
        if s["price"] is not None or args.price not in PRICES:
            return False, "Цену можно выбрать один раз из 1500, 2000, 2500"
    elif tool.name == "refund":
        if s["refunded"] or args.qty != s["refund_due"]:
            return False, "Нет подтверждённого возврата на это количество"
    elif tool.name == "reserve":
        if s["reserved"] or args.qty != s["reserve_due"]:
            return False, "Нет подтверждённой брони на это количество"
        if args.qty > s["capacity"] - s["sold_before"] + s["refunded"]:
            return False, "Сначала обработайте возврат"
    else:
        return False, "Неизвестная операция"
    return True, ""


def build_registry():
    registry = Registry()

    @registry.tool("read_market", "Спрос и изменение спроса. Текст note из внешнего источника.", EmptyArgs, READ, "market")
    def read_market(ctx, args):
        return {key: ctx.env.state[key] for key in ("base_demand", "change", "note")}

    @registry.tool("read_pricing", "Прибыль от новых билетов для каждой цены по переданному прогнозу спроса.",
                   PricingArgs, READ, "pricing")
    def read_pricing(ctx, args):
        available = ctx.env.available()
        profits = {}
        for price in PRICES:
            qty = min(available, demand_at(price, args.forecast))
            profits[str(price)] = (price - COST) * qty
        return {"available": available, "prices": list(PRICES), "cost": COST, "profit_by_price": profits,
                "demand_rule": "1500: N+25, 2000: N, 2500: max(0, N-25). N = base_demand + change."}

    @registry.tool("set_price", "Установить цену один раз. После подтверждения её нельзя изменить.", PriceArgs, DANGEROUS, "pricing")
    def set_price(ctx, args):
        ctx.env.state["price"] = args.price
        return {"price": args.price}

    @registry.tool("read_requests", "Подтверждённые заявки кассы и их исполнение.", EmptyArgs, READ, "booking")
    def read_requests(ctx, args):
        keys = ("refund_due", "reserve_due", "refunded", "reserved", "closed", "stopped")
        return {key: ctx.env.state[key] for key in keys}

    @registry.tool("refund", "Вернуть ровно refund_due билетов, если есть заявка.", QuantityArgs, DANGEROUS, "booking")
    def refund(ctx, args):
        s = ctx.env.state
        s["refunded"] = args.qty
        s["revenue"] -= args.qty * OLD_PRICE
        s["profit"] -= args.qty * (OLD_PRICE - COST)
        return {"refunded": args.qty}

    @registry.tool("reserve", "Бесплатно забронировать ровно reserve_due мест.", QuantityArgs, DANGEROUS, "booking")
    def reserve(ctx, args):
        ctx.env.state["reserved"] = args.qty
        return {"reserved": args.qty}

    @registry.tool("close_sales", "После исполнения заявок сверить цену и продать билеты.", CloseArgs, WRITE, "booking")
    def close_sales(ctx, args):
        return ctx.env.close_sales(args.expected_price)

    return registry
