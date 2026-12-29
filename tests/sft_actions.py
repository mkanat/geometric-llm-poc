"""Check generated action traces using only visible messages and inert tool data."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


type Message = Mapping[str, object]
type Fields = dict[str, object]

_SIGNATURES = {
    "lookup_inventory": {"sku": "string"},
    "check_warehouse": {"warehouse": "string"},
    "quote_shipment": {"warehouse": "string", "quantity": "integer"},
    "check_tariff": {"sku": "string", "warehouse": "string"},
    "verify_carrier": {"warehouse": "string", "quantity": "integer"},
    "run_python": {"code": "string"},
}
_WAREHOUSE_SYSTEM = (
    "Use the declared tools to verify inventory, warehouse availability, and shipping "
    + "before reporting the exact final total cost and budget status."
)
_PYTHON_SYSTEM = (
    "Use `run_python` to execute Python 3 code in an isolated sandbox. "
    + r"Print the resulting integer on its own final line, then write the final answer inside \boxed{...}."
)
_ABSTAIN = "INSUFFICIENT_EVIDENCE"
_KEEP = {
    "vowels (a, e, i, o, u)": "aeiou",
    "letters in a-m": "abcdefghijklm",
    "letters in n-z": "nopqrstuvwxyz",
    "letters in r, s, t, l, n, e": "rstlne",
}


def fields(value: object) -> Fields:
    assert isinstance(value, dict), "Expected a JSON object"
    return cast("Fields", value)


def text_value(value: object) -> str:
    assert isinstance(value, str), "Expected text"
    assert value.strip(), "Expected nonempty text"
    return value


def integer(value: object) -> int:
    assert type(value) is int, "Expected an integer"
    assert value > 0, "Expected a positive integer"
    return value


def values_list(value: object) -> list[object]:
    assert isinstance(value, list), "Expected a JSON list"
    return cast("list[object]", value)


def _unique_object(pairs: list[tuple[str, object]]) -> Fields:
    obj = dict(pairs)
    assert len(obj) == len(pairs), "Duplicate JSON key"
    return obj


def message_json(message: Message) -> Fields:
    raw = cast(
        "object",
        json.loads(text_value(message["content"]), object_pairs_hook=_unique_object),
    )
    return fields(raw)


def _match(pattern: str, value: str) -> re.Match[str]:
    match = re.fullmatch(pattern, value)
    assert match, "Unexpected generated text structure"
    return match


def _declared_tools(system: Message, expected: set[str]) -> None:
    assert system.keys() == {"role", "content", "tools"}
    seen: set[str] = set()
    for item in values_list(system["tools"]):
        declaration = fields(item)
        assert declaration.keys() == {"type", "function"}
        assert declaration["type"] == "function"
        function = fields(declaration["function"])
        assert function.keys() == {"name", "description", "parameters"}
        _ = text_value(function["description"])
        name = text_value(function["name"])
        assert name in expected, "Unexpected tool declaration"
        assert name not in seen, "Duplicate tool declaration"
        seen.add(name)
        signature = _SIGNATURES[name]
        params = fields(function["parameters"])
        assert params.keys() == {"type", "properties", "required"}
        assert params["type"] == "object"
        required = [text_value(value) for value in values_list(params["required"])]
        assert len(required) == len(signature)
        assert set(required) == signature.keys()
        assert params["properties"] == {
            key: {"type": kind} for key, kind in signature.items()
        }, "Unexpected declared argument schema"
    assert seen == expected, "Missing tool declaration"


@dataclass
class _Actions:
    messages: Sequence[Message]
    offset: int
    seen: set[str]

    def take(self, name: str, **expected: object) -> Fields:
        assert self.offset + 1 < len(self.messages), "Missing call or response"
        send, receive = self.messages[self.offset : self.offset + 2]
        self.offset += 2
        assert send.keys() == {"role", "content", "tool_calls"}
        assert send["role"] == "assistant"
        assert send["content"] == ""
        assert receive.keys() == {"role", "content", "name", "tool_call_id"}
        assert receive["role"] == "tool"
        assert receive["name"] == name
        (raw_call,) = values_list(send["tool_calls"])
        call = fields(raw_call)
        assert call.keys() == {"id", "name", "arguments"}
        call_id = text_value(call["id"])
        assert call_id not in self.seen, "Invalid call linkage: reused call ID"
        assert receive["tool_call_id"] == call_id, (
            "Invalid call linkage: response ID mismatch"
        )
        self.seen.add(call_id)
        assert call["name"] == name, "Wrong next tool"
        args = fields(call["arguments"])
        signature = _SIGNATURES[name]
        assert args.keys() == signature.keys()
        for key, kind in signature.items():
            assert type(args[key]) is (int if kind == "integer" else str), (
                "Invalid argument type"
            )
        assert args == expected, "Wrong arguments for observed task state"
        return message_json(receive)

    def finish(self) -> None:
        assert self.offset == len(self.messages), "Unexpected extra action"


def _column_line(left: int, op: str, right: int) -> str:
    """Derive the columns from the input numbers, including each incoming carry."""
    result = left + right if op == "+" else left * right
    if op == "+" and (min(left, right) == 0 or max(left, right) < 10):
        return f"{left} + {right} = {result}"
    width = len(str(left)) if op == "*" else max(len(str(left)), len(str(right)))
    carry = 0
    columns: list[str] = []
    for index in range(width):
        place = cast("int", 10**index)
        x = left // place % 10
        y = right if op == "*" else right // place % 10
        value = (x + y if op == "+" else x * y) + carry
        incoming = f" + {carry}" if carry else ""
        carry = value // 10 if index + 1 < width else 0
        outgoing = f" carry {carry}" if carry else ""
        columns.append(f"{x} {op} {y}{incoming} = {value}{outgoing}")
    return f"{left} {op} {right}: {', '.join(columns)} -> {result}"


def _partial_products(multiplicand: int, multiplier: int) -> list[str]:
    running = 0
    rows: list[str] = []
    additions: list[str] = []
    for index, digit in enumerate(reversed(str(multiplier))):
        digit_value = int(digit)
        if digit_value == 0:
            continue
        place = cast("int", 10**index)
        product = multiplicand * digit_value
        if digit_value != 1:
            rows.append(_column_line(multiplicand, "*", digit_value))
        if place != 1 or digit_value == 1:
            rows.append(f"{product} * {place} = {product * place}")
        shifted = product * place
        if running:
            additions.append(_column_line(running, "+", shifted))
        running += shifted
    return rows + additions


def _check_product(lines: list[str], left: int, right: int) -> None:
    equation = f"{left} * {right} = {left * right}"
    if lines == [equation]:
        return
    assert lines.pop() == f"Product: {equation}", "Wrong product operands or total"
    assert lines in (
        _partial_products(left, right),
        _partial_products(right, left),
    ), "Wrong multiplication columns or partial products"


def _comparison(left: int, right: int) -> str:
    if left == right:
        detail = "identical digits"
        relation = "=="
    elif len(str(left)) != len(str(right)):
        detail = f"{len(str(left))} vs {len(str(right))} digits"
        relation = "<" if left < right else ">"
    else:
        relation = "<" if left < right else ">"
        place = cast("int", 10 ** (len(str(left)) - 1))
        while left // place == right // place:
            place //= 10
        detail = (
            f"{len(str(left))} digits each, {place}s digit "
            f"{left // place % 10} {relation} {right // place % 10}"
        )
    result = str(left <= right).lower()
    return f"Compare {left} vs {right}: {detail} -> {left} {relation} {right} ({left} <= {right} is {result})."


def documents(block: str) -> dict[str, str]:
    docs: dict[str, str] = {}
    for line in block.splitlines():
        doc_id, record = _match(r"\[(DOC-\d+)\] (.+)", line).groups()
        assert doc_id not in docs, "Duplicate evidence ID"
        docs[doc_id] = record
    return docs


_LEGACY = r"Legacy memo: Project \w+ previously listed [\w ]+ at hub \w+ with deprecated unit cost [1-9]\d* credits \(superseded\)\."
_ARCHIVE = (
    r"Archive note \d+: Routine audit for auxiliary depot \w+ reference \w+-\d+ recorded batch balance "
    + r"\d+ and status nominal under inspection cycle \d+\."
)


def _check_grounded(prompt: str, final: Message) -> str:  # noqa: PLR0914
    blob, question = prompt.split("\n\n")
    project, lead, hub = _match(
        r"Using only the active records above, compute the total credit cost \(units \* unit cost\) "
        + r"for Project (\w+) led by ([\w ]+) at hub (\w+)\. "
        + r'Reply with JSON: \{"answer": <int or "INSUFFICIENT_EVIDENCE">, "evidence_ids": \[<DOC IDs>\]\}\.',
        question,
    ).groups()
    docs = documents(blob)
    assert sum(bool(re.fullmatch(_LEGACY, record)) for record in docs.values()) == 1
    active = {
        key: record
        for key, record in docs.items()
        if not re.fullmatch(f"(?:{_LEGACY}|{_ARCHIVE})", record)
    }
    assert len(active) == 3, "Unexpected active evidence or conflicting records"
    (assignment,) = [
        key
        for key, record in active.items()
        if record == f"Project {project} is assigned to lead {lead} at hub {hub}."
    ]
    ((order, units),) = [
        (key, int(match[1]))
        for key, record in active.items()
        if (
            match := re.fullmatch(
                rf"Hub {hub} authorized ([1-9]\d*) units for Project {project}\.",
                record,
            )
        )
    ]
    (price,) = active.keys() - {assignment, order}
    price_project, price_hub, unit_cost = _match(
        r"Current unit cost for Project (\w+) at hub (\w+) is ([1-9]\d*) credits\.",
        active[price],
    ).groups()
    reasoning = text_value(final["reasoning"]).splitlines()
    answer = message_json(final)
    assert answer.keys() == {"answer", "evidence_ids"}
    assert reasoning[:2] == [
        f"Target: {project}, {hub}.",
        f"Assignment: {assignment}. Units: {order}, {units}.",
    ], "Unverified assignment or quantity in reasoning"
    if (price_project, price_hub) != (project, hub):
        assert answer == {"answer": _ABSTAIN, "evidence_ids": []}, (
            "Unsupported answer or citation"
        )
        assert reasoning[2:] == [
            f"Price: {price}, {price_project}, {price_hub}. Mismatch.",
            f"No active price for {project} at {hub}.",
        ], "Wrong reason to abstain"
        return "grounded_abstain"
    evidence = [text_value(value) for value in values_list(answer["evidence_ids"])]
    assert sorted(evidence) == sorted([assignment, order, price]), (
        "Illegal or missing evidence citation"
    )
    cost = int(unit_cost)
    assert integer(answer["answer"]) == units * cost, "Wrong grounded total"
    assert reasoning[2:4] == [
        f"Price: {price}, {project}, {hub}. Match.",
        f"{units} units at {cost} each.",
    ], "Unverified price in reasoning"
    _check_product("\n".join(reasoning[4:]).removesuffix(".").splitlines(), units, cost)
    return "grounded_supported"


def _warehouse_request(prompt: str, system: Message) -> tuple[int, str, int, str]:
    if "\n\n" in prompt:
        catalog, prompt = prompt.split("\n\n")
        labels: set[str] = set()
        for line in catalog.splitlines():
            label = _match(
                r"\[(CATALOG-\d+)\] Auxiliary item SKU-AUX-\d+ routed via depot \w+ "
                + r"archive rate \d+ credits/unit under logistics notice \d+\.",
                line,
            )[1]
            assert label not in labels, "Duplicate catalog entry"
            labels.add(label)
        assert labels
    assert prompt.startswith("We need a quote for "), (
        "Request asks for order placement instead of a quote"
    )
    quantity, sku, budget, fees = _match(
        r"We need a quote for ([1-9]\d*) units of (SKU-\d+)\. Our total budget limit is (-?\d+) credits\. "
        + r"Check inventory, verify warehouse availability \(follow fallback warehouses if any are offline\), "
        + r"get a shipment quote(?:, include (tariff(?: and carrier)?) surcharges)?, and "
        + r'reply with JSON \{"total_cost": <int>, "within_budget": <bool>, "warehouse": <str>\}\.',
        prompt,
    ).groups(default="")
    tools = {"lookup_inventory", "check_warehouse", "quote_shipment"}
    extra = ""
    if fees:
        tools.add("check_tariff")
        extra = " Also check regional tariffs"
        if fees == "tariff and carrier":
            tools.add("verify_carrier")
            extra += " and verify carrier fees"
        extra += " before reporting the total."
    _declared_tools(system, tools)
    assert system["content"] == _WAREHOUSE_SYSTEM + extra, (
        "Conflicting warehouse instructions"
    )
    return int(quantity), sku, int(budget), fees


def _inventory(actions: _Actions, sku: str, quantity: int) -> tuple[int, list[str]]:
    inventory = actions.take("lookup_inventory", sku=sku)
    assert inventory.keys() - {"fallback_chain"} == {
        "sku",
        "unit_price",
        "stock",
        "primary_warehouse",
        "backup_warehouse",
    }
    assert inventory["sku"] == sku
    assert integer(inventory["stock"]) >= quantity, "Insufficient inventory"
    primary, backup = (
        text_value(inventory[key]) for key in ("primary_warehouse", "backup_warehouse")
    )
    catalog = inventory.get("fallback_chain", [primary, backup])
    chain = [text_value(value) for value in values_list(catalog)]
    assert 2 <= len(chain) <= 4
    assert len(set(chain)) == len(chain)
    assert (chain[0], chain[-1]) == (primary, backup), "Inconsistent fallback chain"
    return integer(inventory["unit_price"]), chain


def _check_availability(actions: _Actions, chain: list[str]) -> int:
    for index, (warehouse, next_warehouse) in enumerate(pairwise(chain)):
        unavailable = actions.take("check_warehouse", warehouse=warehouse)
        assert unavailable == {
            "warehouse": warehouse,
            "status": "offline",
            "error": "warehouse_maintenance" if index == 0 else "warehouse_capacity",
            "next_fallback": next_warehouse,
        }, "Wrong fallback or unsupported offline status"
    warehouse = chain[-1]
    available = actions.take("check_warehouse", warehouse=warehouse)
    assert available.keys() == {"warehouse", "status", "handling_fee"}
    assert available["warehouse"] == warehouse
    assert available["status"] == "online"
    return integer(available["handling_fee"])


def _check_quote(  # noqa: PLR0913, PLR0917
    actions: _Actions, quantity: int, sku: str, warehouse: str, handling: int, fees: str
) -> tuple[int, int, int]:
    tariff = carrier = 0
    if fees:
        response = actions.take("check_tariff", sku=sku, warehouse=warehouse)
        assert response.keys() == {"warehouse", "sku", "tariff_fee"}
        assert response["warehouse"] == warehouse
        assert response["sku"] == sku
        tariff = integer(response["tariff_fee"])
    quote = actions.take("quote_shipment", warehouse=warehouse, quantity=quantity)
    assert quote.keys() == {"warehouse", "quantity", "shipping_cost", "handling_fee"}
    assert quote["warehouse"] == warehouse
    assert integer(quote["quantity"]) == quantity
    assert integer(quote["handling_fee"]) == handling, (
        "Quote disagrees with warehouse handling fee"
    )
    if fees == "tariff and carrier":
        response = actions.take(
            "verify_carrier", warehouse=warehouse, quantity=quantity
        )
        assert response.keys() == {
            "warehouse",
            "quantity",
            "carrier_status",
            "carrier_fee",
        }
        assert response["warehouse"] == warehouse
        assert integer(response["quantity"]) == quantity
        assert response["carrier_status"] == "available"
        carrier = integer(response["carrier_fee"])
    return integer(quote["shipping_cost"]), tariff, carrier


def _check_warehouse(  # noqa: PLR0914
    prompt: str, system: Message, actions: _Actions, final: Message
) -> str:
    quantity, sku, budget, fees = _warehouse_request(prompt, system)
    price, chain = _inventory(actions, sku, quantity)
    handling = _check_availability(actions, chain)
    warehouse = chain[-1]
    shipping, tariff, carrier = _check_quote(
        actions, quantity, sku, warehouse, handling, fees
    )
    actions.finish()

    total = quantity * price + shipping + handling + tariff + carrier
    within = total <= budget
    answer = message_json(final)
    assert type(answer.get("within_budget")) is bool, (
        "Expected a JSON boolean for budget status"
    )
    assert integer(answer["total_cost"]) == total, "Wrong total cost"
    assert answer == {
        "warehouse": warehouse,
        "total_cost": total,
        "within_budget": within,
    }, "Final answer disagrees with observed actions or budget"
    reason = text_value(final["reasoning"]).splitlines()
    assert reason[0] == f"Online warehouse: {warehouse}."
    fee_note = f"Shipping: {shipping}. Handling: {handling}."
    if tariff:
        fee_note += f" Tariff: {tariff}."
    if carrier:
        fee_note += f" Carrier: {carrier}."
    fee_idx = reason.index(fee_note)
    assert reason[1].startswith("Items: ")
    _check_product(
        [reason[1].removeprefix("Items: "), *reason[2:fee_idx]], quantity, price
    )
    running = quantity * price
    cursor = fee_idx + 1
    for charge in (shipping, handling, tariff, carrier):
        if charge:
            assert reason[cursor] == _column_line(running, "+", charge), (
                "Wrong addition or carry"
            )
            running += charge
            cursor += 1
    assert reason[cursor] == f"Total = {total}."
    assert reason[cursor + 2 :] == [f"within_budget = {str(within).lower()}."]
    if budget < 0:
        assert reason[cursor + 1] == (
            f"Compare {total} vs {budget}: non-negative > negative -> {total} > {budget} "
            f"({total} <= {budget} is false)."
        )
        raise AssertionError("Negative procurement budget")
    assert reason[cursor + 1] == _comparison(total, budget), (
        "Wrong budget comparison reasoning"
    )
    return f"warehouse_{len(actions.seen)}"


def _inclusive(lo: str, hi: str) -> range:
    start, end = int(lo), int(hi)
    assert 0 <= start < end <= 1_000, "Malformed or oversized range"
    return range(start, end + 1)


def _rows(blob: str, pattern: str) -> list[tuple[str, ...]]:
    matches = list(re.finditer(pattern, blob))
    assert ", ".join(match[0] for match in matches) == blob, "Malformed inline table"
    return [match.groups() for match in matches]


def _check_snippet(question: str) -> tuple[str, int, str]:  # noqa: PLR0914
    match = _match(
        r"The snippet below is meant to compute `sum\((i \* i|i \* [1-9]\d* \+ [1-9]\d*) "
        + r"for i in range\((\d+), (\d+) \+ 1\) if i % ([1-9]\d*) == (\d+)\)` "
        + r"inclusive of both endpoints, but (has an off-by-one bug|skips the lower endpoint|"
        + r"adds `i` instead of `i \* i`):\n```python\n([\s\S]+)```\n",
        question,
    )
    term, lo, hi, divisor, rem, bug, shown = match.groups()
    values = _inclusive(lo, hi)
    mod, residue = int(divisor), int(rem)
    assert residue < mod
    chosen = [value for value in values if value % mod == residue]
    if term == "i * i":
        total = sum(value**2 for value in chosen)
    else:
        _, _, factor, _, addend = term.split()
        total = sum(value * int(factor) + int(addend) for value in chosen)
    correct = (
        f"total = 0\nfor i in range({lo}, {hi} + 1):\n"
        f"    if i % {mod} == {residue}:\n        total += {term}\nprint(total)\n"
    )
    if bug == "has an off-by-one bug":
        assert values[-1] in chosen
        broken = correct.replace(f"{hi} + 1", hi, 1)
    elif bug == "skips the lower endpoint":
        assert values[0] in chosen
        broken = correct.replace(f"range({lo},", f"range({int(lo) + 1},", 1)
    else:
        assert term == "i * i"
        assert sum(chosen) != total
        broken = correct.replace("total += i * i", "total += i", 1)
    assert shown == broken, "Snippet does not exhibit the described bug"
    return "python_snippet", total, correct


def _python_grounded(question: str) -> tuple[str, int, str]:
    context, query = question.split("\n\n")
    project, hub = _match(
        r"Using only the active records above, use the `run_python` tool to compute "
        + r"`units \* unit_cost \+ surcharge` for Project (\w+) at hub (\w+), and",
        query,
    ).groups()
    docs = documents(context)
    assert docs.keys() == {"DOC-11", "DOC-17", "DOC-23"}
    _ = _match(_LEGACY, docs["DOC-11"])
    units = _match(
        rf"Project {project} is assigned to lead [\w ]+ at hub {hub} with ([1-9]\d*) authorized units\.",
        docs["DOC-17"],
    )[1]
    cost, fee = _match(
        rf"Active unit cost for Project {project} at hub {hub} is ([1-9]\d*) credits, "
        + r"with a flat hub surcharge of ([1-9]\d*) credits\.",
        docs["DOC-23"],
    ).groups()
    return (
        "python_evidence",
        int(units) * int(cost) + int(fee),
        f"print({units} * {cost} + {fee})\n",
    )


def _python_expected(prompt: str) -> tuple[str, int, str]:  # noqa: PLR0911, PLR0914
    question, ending, empty = prompt.partition(
        " the final integer inside \\boxed{...}."
    )
    assert ending
    assert not empty
    if question.startswith("The snippet"):
        return _check_snippet(
            question.removesuffix(
                "Fix and run it with the `run_python` tool, then place"
            )
        )
    if question.startswith("[DOC-"):
        return _python_grounded(question.removesuffix(" write"))
    question, use_tool, direction = question.partition(" Use the `run_python` tool")
    assert use_tool
    assert direction in {
        " and write",
        " and place",
        " to calculate the exact value and place",
    }
    if question.startswith("Compute the sum"):
        factor, addend, modulus, lo, hi = _match(
            r"Compute the sum of `\(i \* (\d+) \+ (\d+)\) % ([1-9]\d*)` for all integers "
            + r"`i` from `(\d+)` to `(\d+)` inclusive\.",
            question,
        ).groups()
        value = sum(
            (idx * int(factor) + int(addend)) % int(modulus)
            for idx in _inclusive(lo, hi)
        )
        code = (
            f"total = sum((i * {factor} + {addend}) % {modulus} for i in range({lo}, {hi} + 1))\n"
            "print(total)\n"
        )
        return "python_modular_sum", value, code
    if question.startswith("Given order"):
        blob, threshold = _match(
            r"Given order records `\(item, qty, unit_price\)`: `\[(.+)\]`, compute the total "
            + r"revenue `sum\(qty \* unit_price\)` over records with `qty >= ([1-9]\d*)`\.",
            question,
        ).groups()
        table = _rows(blob, r"\('([a-z]+)', ([1-9]\d*), ([1-9]\d*)\)")
        assert 5 <= len(table) <= 7
        assert len({item for item, _, _ in table}) == len(table)
        value = sum(
            int(qty) * int(cost) for _, qty, cost in table if int(qty) >= int(threshold)
        )
        code = f"rows = [{blob}]\nans = sum(q * p for _, q, p in rows if q >= {threshold})\nprint(ans)\n"
        return "python_orders", value, code
    if question.startswith("Find the sum"):
        lo, hi = _match(
            r"Find the sum of all prime numbers between `(\d+)` and `(\d+)` inclusive\.",
            question,
        ).groups()
        value = sum(
            n
            for n in _inclusive(lo, hi)
            if n > 1 and all(n % divisor for divisor in range(2, math.isqrt(n) + 1))
        )
        code = (
            "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    d = 2\n"
            + "    while d * d <= n:\n        if n % d == 0:\n            return False\n"
            + "        d += 1\n    return True\n\n"
            + f"print(sum(n for n in range({lo}, {hi} + 1) if is_prime(n)))\n"
        )
        return "python_primes", value, code
    if question.startswith("For the lowercase"):
        assert "0-based index in the original string" in question, (
            "Checksum index is ambiguous"
        )
        string, description = _match(
            r"For the lowercase string `([a-z]+)`, compute the weighted checksum "
            + r"`sum\(\(idx \+ 1\) \* \(ord\(ch\) - 96\)\)` where `idx` is the character\u2019s 0-based index in the original string, "
            + r"summing only characters that are (.+)\.",
            question,
        ).groups()
        keep = _KEEP[description]
        value = sum(
            idx * (ord(ch) - ord("a") + 1)
            for idx, ch in enumerate(string, 1)
            if ch in keep
        )
        code = (
            f"s = {string!r}\nkeep = set({keep!r})\n"
            "print(sum((i + 1) * (ord(c) - 96) for i, c in enumerate(s) if c in keep))\n"
        )
        return "python_checksum", value, code
    if question.startswith("A distributor"):
        boxes, parts, cost, overhead, sold, price = _match(
            r"A distributor buys ([1-9]\d*) boxes containing ([1-9]\d*) parts each at \$([1-9]\d*) per part, "
            + r"plus \$([1-9]\d*) in shipping overhead\. It sells (\d+) parts at \$([1-9]\d*) each\. "
            + r"What is the net profit \(revenue minus total cost, in dollars\)\?",
            question,
        ).groups()
        assert int(sold) <= int(boxes) * int(parts), "More parts sold than available"
        value = (
            int(sold) * int(price) - int(boxes) * int(parts) * int(cost) - int(overhead)
        )
        code = f"cost = {boxes} * {parts} * {cost} + {overhead}\nrev = {sold} * {price}\nprint(rev - cost)\n"
        return "python_profit", value, code
    blob, target = _match(
        r"Given records `records = \[(.+)\]`, compute the total `units \* rate` across all records "
        + r"where `dept == '([a-z]+)'` and `active` is `True`\.",
        question,
    ).groups()
    records = _rows(
        blob,
        r"\{'dept': '([a-z]+)', 'active': (True|False), 'units': ([1-9]\d*), 'rate': ([1-9]\d*)\}",
    )
    assert len(records) == 7
    value = sum(
        int(units) * int(rate)
        for dept, active, units, rate in records
        if dept == target and active == "True"
    )
    code = (
        f"records = [{blob}]\n"
        f"print(sum(r['units'] * r['rate'] for r in records if r['dept'] == {target!r} and r['active']))\n"
    )
    return "python_records", value, code


def _check_python(
    prompt: str, system: Message, actions: _Actions, final: Message
) -> str:
    assert system["content"] == _PYTHON_SYSTEM
    _declared_tools(system, {"run_python"})
    family, value, expected_script = _python_expected(prompt)
    # Full static matching binds the executable action to the prompt's operands.
    # A hard-coded print of the right result does not establish that the tool calculated it.
    reply = actions.take("run_python", code=expected_script)
    actions.finish()
    assert reply.keys() == {"ok", "stdout", "error", "truncated"}
    assert reply["ok"] is True
    assert reply["truncated"] is False
    assert reply["error"] is None
    assert reply["stdout"] == f"{value}\n", (
        "Tool output differs from independent calculation"
    )
    assert final["content"] == rf"The computed result is \boxed{{{value}}}."
    return family


def _check_action_messages(messages: Sequence[Message]) -> str:
    if messages[0]["role"] == "user":
        user, final = messages
        assert user.keys() == {"role", "content"}
        assert final.keys() == {"role", "content", "reasoning"}
        assert final["role"] == "assistant"
        return _check_grounded(text_value(user["content"]), final)
    system, user, *middle, final = messages
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert user.keys() == {"role", "content"}
    assert final["role"] == "assistant"
    actions = _Actions(middle, 0, set())
    prompt = text_value(user["content"])
    if text_value(system["content"]).startswith("Use `run_python`"):
        assert final.keys() == {"role", "content"}
        return _check_python(prompt, system, actions, final)
    assert final.keys() == {"role", "content", "reasoning"}
    return _check_warehouse(prompt, system, actions, final)


def check_action_conversation(messages: Sequence[Message]) -> str:
    """Verify a generated action or evidence conversation and return its visible family.

    The oracle uses the prompt and each preceding observation. Python inputs
    are compared with their template's static source and never executed.
    """
    try:
        return _check_action_messages(messages)
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise AssertionError("Malformed generated action conversation") from error
