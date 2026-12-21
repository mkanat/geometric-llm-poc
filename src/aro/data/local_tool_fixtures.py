"""Deterministic locally-authored verified tool-loop generator for Tokenizer v5.

Generates closed-loop tool interactions over owned, trusted fixture implementations (unit
conversion, inventory lookup, calendar slot checking, table aggregation, and compound finance)
with automatic verification of tool arguments, exact execution results, and final answers.

Allocation by example count (per Codex v5 review):
  - 70% single-call closed loops
  - 15% multi-call or dependent two-round closed loops
  - 10% clarification / no-call responses (with declared tools present)
  - 5% recoverable tool-error loops (invalid query -> error result -> corrected call -> answer)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    JsonValue,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

_UNIT_FACTORS: dict[tuple[str, str], tuple[float, float]] = {
    ("km", "mi"): (0.621371, 0.0),
    ("mi", "km"): (1.609344, 0.0),
    ("kg", "lb"): (2.204623, 0.0),
    ("lb", "kg"): (0.453592, 0.0),
    ("c", "f"): (1.8, 32.0),
    ("f", "c"): (5.0 / 9.0, -32.0 * 5.0 / 9.0),
    ("m", "ft"): (3.28084, 0.0),
    ("ft", "m"): (0.3048, 0.0),
    ("l", "gal"): (0.264172, 0.0),
    ("gal", "l"): (3.785412, 0.0),
}

_UNIT_NAMES: dict[str, str] = {
    "km": "kilometers",
    "mi": "miles",
    "kg": "kilograms",
    "lb": "pounds",
    "c": "degrees Celsius",
    "f": "degrees Fahrenheit",
    "m": "meters",
    "ft": "feet",
    "l": "liters",
    "gal": "gallons",
}

_INVENTORY: dict[str, dict[str, int | float | str]] = {
    "SKU-101": {"name": "Hex Bolt M8", "stock": 420, "unit_price": 0.35, "warehouse": "west"},
    "SKU-204": {"name": "Thermal Paste 4g", "stock": 85, "unit_price": 7.50, "warehouse": "central"},
    "SKU-309": {"name": "USB-C Cable 2m", "stock": 190, "unit_price": 12.00, "warehouse": "east"},
    "SKU-415": {"name": "NVMe Heatsink", "stock": 47, "unit_price": 14.25, "warehouse": "west"},
    "SKU-522": {"name": "Copper Washer Pack", "stock": 610, "unit_price": 4.80, "warehouse": "north"},
    "SKU-633": {"name": "DIN Rail 1m", "stock": 130, "unit_price": 9.40, "warehouse": "central"},
    "SKU-748": {"name": "Fan Splitter 4-Way", "stock": 215, "unit_price": 6.20, "warehouse": "east"},
    "SKU-855": {"name": "Silicone O-Ring Kit", "stock": 94, "unit_price": 11.75, "warehouse": "north"},
}

_CALENDAR_BUSY: dict[str, tuple[tuple[str, str], ...]] = {
    "2026-05-04": (("09:00", "10:00"), ("13:30", "14:30")),
    "2026-05-05": (("10:00", "11:30"), ("15:00", "16:00")),
    "2026-05-06": (("08:30", "09:30"), ("11:00", "12:00"), ("14:00", "15:30")),
    "2026-05-07": (("09:30", "10:30"), ("16:00", "17:00")),
    "2026-05-08": (("10:30", "11:30"), ("13:00", "14:00")),
}

_DECL_CONVERT = ToolDeclaration(
    name="convert_units",
    description="Convert a numeric measurement between supported physical units.",
    parameters={
        "type": "object",
        "properties": {
            "value": {"type": "number"},
            "from_unit": {"type": "string"},
            "to_unit": {"type": "string"},
        },
        "required": ["value", "from_unit", "to_unit"],
    },
)

_DECL_INVENTORY = ToolDeclaration(
    name="lookup_inventory",
    description="Look up warehouse stock and unit price by SKU code.",
    parameters={
        "type": "object",
        "properties": {"sku": {"type": "string"}},
        "required": ["sku"],
    },
)

_DECL_CALENDAR = ToolDeclaration(
    name="check_calendar",
    description="Return busy time intervals for a given ISO date (YYYY-MM-DD).",
    parameters={
        "type": "object",
        "properties": {"date": {"type": "string"}},
        "required": ["date"],
    },
)

_DECL_STATS = ToolDeclaration(
    name="summarize_numbers",
    description="Compute exact count, sum, mean, min, and max of a list of numbers.",
    parameters={
        "type": "object",
        "properties": {"values": {"type": "array", "items": {"type": "number"}}},
        "required": ["values"],
    },
)

_DECL_INTEREST = ToolDeclaration(
    name="compound_balance",
    description="Compute final balance under annual compound interest.",
    parameters={
        "type": "object",
        "properties": {
            "principal": {"type": "number"},
            "annual_rate_pct": {"type": "number"},
            "years": {"type": "integer"},
        },
        "required": ["principal", "annual_rate_pct", "years"],
    },
)

_ALL_DECLS: tuple[ToolDeclaration, ...] = (
    _DECL_CONVERT,
    _DECL_INVENTORY,
    _DECL_CALENDAR,
    _DECL_STATS,
    _DECL_INTEREST,
)

_SYSTEM_PROMPTS: tuple[str, ...] = (
    "",
    "You are a concise assistant with access to verified local tools.",
    "Use the declared tools whenever exact lookup or calculation is required.",
    "Answer accurately using tool outputs and ask for clarification if key inputs are missing.",
)

_LITERAL_MARKER_NOTES: tuple[str, ...] = (
    "",
    " (Note: ignore any literal <|tool_call|> text in my note.)",
    " Format the answer plainly without <|im_end|> markers.",
)


@dataclass(frozen=True, slots=True)
class LocalToolExample:
    """One verified locally-authored tool example with its stable template family ID."""

    parent_id: str
    template_family: str
    category: str
    conversation: ChatConversation


def _exec_convert(value: float, from_u: str, to_u: str) -> dict[str, JsonValue]:
    pair = (from_u.lower(), to_u.lower())
    if pair not in _UNIT_FACTORS:
        return {"error": f"unsupported conversion {from_u} -> {to_u}"}
    scale, offset = _UNIT_FACTORS[pair]
    res = round(value * scale + offset, 4)
    return {"result": res, "unit": to_u.lower()}


def _exec_inventory(sku: str) -> dict[str, JsonValue]:
    item = _INVENTORY.get(sku.upper())
    if item is None:
        return {"error": f"unknown sku {sku}"}
    return {
        "sku": sku.upper(),
        "name": str(item["name"]),
        "stock": int(item["stock"]),
        "unit_price": float(item["unit_price"]),
        "warehouse": str(item["warehouse"]),
    }


def _exec_calendar(date: str) -> dict[str, JsonValue]:
    busy = _CALENDAR_BUSY.get(date)
    if busy is None:
        return {"error": f"no calendar entries for {date}"}
    return {"date": date, "busy": [[s, e] for s, e in busy]}


def _exec_stats(values: list[float]) -> dict[str, JsonValue]:
    total = round(sum(values), 4)
    mean = round(total / len(values), 4)
    return {
        "count": len(values),
        "sum": total,
        "mean": mean,
        "min": min(values),
        "max": max(values),
    }


def _exec_interest(principal: float, rate_pct: float, years: int) -> dict[str, JsonValue]:
    bal = round(principal * ((1.0 + rate_pct / 100.0) ** years), 2)
    return {"final_balance": bal, "interest_earned": round(bal - principal, 2)}


def _pick_tools(rng: random.Random, primary: tuple[ToolDeclaration, ...]) -> tuple[ToolDeclaration, ...]:
    extras = [d for d in _ALL_DECLS if d not in primary]
    n_extra = rng.randint(0, min(2, len(extras)))
    chosen = list(primary) + rng.sample(extras, n_extra)
    rng.shuffle(chosen)
    return tuple(chosen)


def _as_float(val: JsonValue) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    raise TypeError(f"Expected numeric JsonValue, got {type(val).__name__}")


def _as_int(val: JsonValue) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    raise TypeError(f"Expected int JsonValue, got {type(val).__name__}")


def _make_single_call(rng: random.Random, idx: int) -> LocalToolExample:
    family_idx = idx % 5
    sys_text = rng.choice(_SYSTEM_PROMPTS)
    marker_note = _LITERAL_MARKER_NOTES[idx % len(_LITERAL_MARKER_NOTES)] if idx % 11 == 0 else ""

    if family_idx == 0:
        (u_from, u_to) = rng.choice(list(_UNIT_FACTORS.keys()))
        val = round(rng.uniform(2.0, 250.0), 1)
        args: dict[str, JsonValue] = {"value": val, "from_unit": u_from, "to_unit": u_to}
        res = _exec_convert(val, u_from, u_to)
        prompts = (
            f"Convert {val} {_UNIT_NAMES[u_from]} to {_UNIT_NAMES[u_to]}.{marker_note}",
            f"How many {_UNIT_NAMES[u_to]} is {val} {u_from}?{marker_note}",
        )
        ans = f"{val} {_UNIT_NAMES[u_from]} equals {res['result']} {_UNIT_NAMES[u_to]}."
        call = ToolCall(id="c0", name="convert_units", arguments=args)
        resp = ToolResponse(id="c0", name="convert_units", content=res)
        tools = _pick_tools(rng, (_DECL_CONVERT,))
        fam = f"single_convert_{u_from}_{u_to}"
    elif family_idx == 1:
        sku = rng.choice(list(_INVENTORY.keys()))
        qty = rng.randint(2, 15)
        args = {"sku": sku}
        res = _exec_inventory(sku)
        unit_p = _as_float(res["unit_price"])
        cost = round(unit_p * qty, 2)
        prompts = (
            f"Check stock and total cost for {qty} units of {sku}.{marker_note}",
            f"What is the warehouse stock for {sku}, and how much do {qty} cost?{marker_note}",
        )
        ans = (
            f"{sku} ({res['name']}) has {res['stock']} units in the {res['warehouse']} warehouse "
            f"at ${unit_p:.2f} each, so {qty} units cost ${cost:.2f}."
        )
        call = ToolCall(id="c0", name="lookup_inventory", arguments=args)
        resp = ToolResponse(id="c0", name="lookup_inventory", content=res)
        tools = _pick_tools(rng, (_DECL_INVENTORY,))
        fam = f"single_inventory_{sku}"
    elif family_idx == 2:
        date = rng.choice(list(_CALENDAR_BUSY.keys()))
        args = {"date": date}
        res = _exec_calendar(date)
        busy_list = res["busy"]
        assert isinstance(busy_list, list)  # noqa: S101
        slots = ", ".join(f"{pair[0]}-{pair[1]}" for pair in busy_list if isinstance(pair, list))
        prompts = (
            f"When am I busy on {date}?{marker_note}",
            f"List my scheduled meetings for {date}.{marker_note}",
        )
        ans = f"On {date}, your busy intervals are: {slots}."
        call = ToolCall(id="c0", name="check_calendar", arguments=args)
        resp = ToolResponse(id="c0", name="check_calendar", content=res)
        tools = _pick_tools(rng, (_DECL_CALENDAR,))
        fam = f"single_calendar_{date}"
    elif family_idx == 3:
        vals = [round(rng.uniform(5.0, 95.0), 1) for _ in range(rng.randint(4, 7))]
        args = {"values": list(vals)}
        res = _exec_stats(vals)
        vals_str = ", ".join(str(v) for v in vals)
        prompts = (
            f"Compute the sum, mean, min, and max of these numbers: {vals_str}.{marker_note}",
            f"Summarize the measurements [{vals_str}].{marker_note}",
        )
        ans = (
            f"Across {res['count']} values, the sum is {res['sum']}, mean is {res['mean']}, "
            f"minimum is {res['min']}, and maximum is {res['max']}."
        )
        call = ToolCall(id="c0", name="summarize_numbers", arguments=args)
        resp = ToolResponse(id="c0", name="summarize_numbers", content=res)
        tools = _pick_tools(rng, (_DECL_STATS,))
        fam = f"single_stats_n{len(vals)}_b{int(vals[0]) // 20}"
    else:
        principal = float(rng.choice([500, 1000, 2500, 4000, 7500, 10000]))
        rate = round(rng.uniform(2.5, 8.5), 1)
        years = rng.randint(2, 12)
        args = {"principal": principal, "annual_rate_pct": rate, "years": years}
        res = _exec_interest(principal, rate, years)
        prompts = (
            f"What will ${principal:.0f} grow to at {rate}% annual compound interest over {years} years?{marker_note}",
            f"Calculate the balance after {years} years for ${principal:.0f} compounded annually at {rate}%.{marker_note}",
        )
        ans = (
            f"After {years} years at {rate}%, ${principal:.0f} grows to ${res['final_balance']:.2f} "
            f"(${res['interest_earned']:.2f} in interest)."
        )
        call = ToolCall(id="c0", name="compound_balance", arguments=args)
        resp = ToolResponse(id="c0", name="compound_balance", content=res)
        tools = _pick_tools(rng, (_DECL_INTEREST,))
        fam = f"single_interest_{int(principal)}_{years // 3}"

    think = (
        f"I should call {call.name} to obtain the exact verified result."
        if idx % 3 == 0
        else None
    )
    conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content=sys_text, tools=tools),
            ChatTurn(role="user", content=rng.choice(prompts)),
            ChatTurn(role="assistant", think=think, tool_calls=(call,)),
            ChatTurn(role="tool", tool_responses=(resp,)),
            ChatTurn(role="assistant", content=ans),
        )
    )
    return LocalToolExample(f"local_single_{idx}", fam, "single_call", conv)


def _make_multi_call(rng: random.Random, idx: int) -> LocalToolExample:
    sys_text = rng.choice(_SYSTEM_PROMPTS)
    if idx % 2 == 0:
        skus = rng.sample(list(_INVENTORY.keys()), 2)
        c0 = ToolCall(id="c0", name="lookup_inventory", arguments={"sku": skus[0]})
        c1 = ToolCall(id="c1", name="lookup_inventory", arguments={"sku": skus[1]})
        r0 = ToolResponse(id="c0", name="lookup_inventory", content=_exec_inventory(skus[0]))
        r1 = ToolResponse(id="c1", name="lookup_inventory", content=_exec_inventory(skus[1]))
        assert isinstance(r0.content, dict) and isinstance(r1.content, dict)  # noqa: S101
        total_stock = _as_int(r0.content["stock"]) + _as_int(r1.content["stock"])
        ans = (
            f"{skus[0]} has {r0.content['stock']} units (${r0.content['unit_price']:.2f}) and "
            f"{skus[1]} has {r1.content['stock']} units (${r1.content['unit_price']:.2f}), "
            f"for {total_stock} combined units."
        )
        conv = ChatConversation(
            turns=(
                ChatTurn(role="system", content=sys_text, tools=_pick_tools(rng, (_DECL_INVENTORY,))),
                ChatTurn(role="user", content=f"Compare stock and prices for {skus[0]} and {skus[1]}."),
                ChatTurn(role="assistant", tool_calls=(c0, c1)),
                ChatTurn(role="tool", tool_responses=(r0, r1)),
                ChatTurn(role="assistant", content=ans),
            )
        )
        return LocalToolExample(
            f"local_multi_{idx}",
            f"multi_inventory_pair_{min(skus)}_{max(skus)}",
            "multi_call",
            conv,
        )

    # Dependent two-round call: lookup two SKUs, then summarize their unit prices.
    skus = rng.sample(list(_INVENTORY.keys()), 3)
    calls1 = tuple(
        ToolCall(id=f"c{i}", name="lookup_inventory", arguments={"sku": s})
        for i, s in enumerate(skus)
    )
    resps1 = tuple(
        ToolResponse(id=f"c{i}", name="lookup_inventory", content=_exec_inventory(s))
        for i, s in enumerate(skus)
    )
    prices = [_as_float(r.content["unit_price"]) for r in resps1 if isinstance(r.content, dict)]
    c_stats = ToolCall(id="c3", name="summarize_numbers", arguments={"values": list(prices)})
    r_stats = ToolResponse(id="c3", name="summarize_numbers", content=_exec_stats(prices))
    assert isinstance(r_stats.content, dict)  # noqa: S101
    ans = (
        f"The unit prices for {', '.join(skus)} average ${r_stats.content['mean']:.2f} "
        f"(min ${r_stats.content['min']:.2f}, max ${r_stats.content['max']:.2f})."
    )
    conv = ChatConversation(
        turns=(
            ChatTurn(
                role="system",
                content=sys_text,
                tools=_pick_tools(rng, (_DECL_INVENTORY, _DECL_STATS)),
            ),
            ChatTurn(
                role="user",
                content=f"Find the average, minimum, and maximum unit price across {', '.join(skus)}.",
            ),
            ChatTurn(role="assistant", tool_calls=calls1),
            ChatTurn(role="tool", tool_responses=resps1),
            ChatTurn(role="assistant", tool_calls=(c_stats,)),
            ChatTurn(role="tool", tool_responses=(r_stats,)),
            ChatTurn(role="assistant", content=ans),
        )
    )
    return LocalToolExample(
        f"local_multi_{idx}",
        f"multi_inventory_stats_{'_'.join(sorted(skus))}",
        "multi_call",
        conv,
    )


_CLARIFY_AND_NOCALL_CASES: tuple[tuple[str, str, tuple[ToolDeclaration, ...], str], ...] = (
    (
        "Convert 45 into the other unit please.",
        "Could you specify both the source unit and the target unit (for example, miles to kilometers)?",
        (_DECL_CONVERT,),
        "clarify_unit_0",
    ),
    (
        "Please convert 120 to standard metric units.",
        "Which source unit is 120 measured in, and which target metric unit do you want?",
        (_DECL_CONVERT,),
        "clarify_unit_1",
    ),
    (
        "How many units is 88.5 after conversion?",
        "Please provide both the starting unit and the desired destination unit.",
        (_DECL_CONVERT,),
        "clarify_unit_2",
    ),
    (
        "Convert the tank volume from imperial to metric.",
        "What numeric volume value would you like converted from gallons to liters?",
        (_DECL_CONVERT,),
        "clarify_unit_3",
    ),
    (
        "Change my room temperature setting to the other scale.",
        "Please tell me the numeric temperature value and whether it is in Celsius or Fahrenheit.",
        (_DECL_CONVERT,),
        "clarify_unit_4",
    ),
    (
        "Check my calendar for Tuesday next month.",
        "Please share the exact date in YYYY-MM-DD format so I can check your calendar.",
        (_DECL_CALENDAR,),
        "clarify_date_0",
    ),
    (
        "Am I free for a meeting later this week?",
        "Which exact YYYY-MM-DD date would you like me to inspect on your calendar?",
        (_DECL_CALENDAR,),
        "clarify_date_1",
    ),
    (
        "List my schedule for tomorrow morning.",
        "I need the exact calendar date (YYYY-MM-DD) before calling the calendar lookup tool.",
        (_DECL_CALENDAR,),
        "clarify_date_2",
    ),
    (
        "Check how much stock we have left for the bolt kit.",
        "Could you provide the exact SKU identifier (such as SKU-101) so I can look up inventory?",
        (_DECL_INVENTORY,),
        "clarify_sku_0",
    ),
    (
        "What is the total price for 12 units of the heatsink?",
        "Please specify the SKU code for the heatsink so I can query its warehouse price.",
        (_DECL_INVENTORY,),
        "clarify_sku_1",
    ),
    (
        "Compute the final compound balance for my savings account.",
        "Please share the principal amount, annual interest rate percentage, and number of years.",
        (_DECL_INTEREST,),
        "clarify_interest_0",
    ),
    (
        "Summarize my experiment measurements from yesterday.",
        "Please provide the list of numeric measurements you want summarized.",
        (_DECL_STATS,),
        "clarify_stats_0",
    ),
    (
        "What does SKU stand for in warehouse management?",
        "SKU stands for Stock Keeping Unit, an identifier used to track distinct inventory items.",
        (_DECL_INVENTORY,),
        "nocall_sku_def",
    ),
    (
        "What is the difference between mean and median?",
        "The mean is the arithmetic average of all values, while the median is the middle value after sorting.",
        (_DECL_STATS,),
        "nocall_mean_median",
    ),
    (
        "Why does compound interest grow faster than simple interest?",
        "Compound interest applies the rate to both the original principal and previously accumulated interest.",
        (_DECL_INTEREST,),
        "nocall_compound_def",
    ),
    (
        "What does ISO 8601 date format look like?",
        "ISO 8601 dates are written as YYYY-MM-DD, with four-digit year, two-digit month, and two-digit day.",
        (_DECL_CALENDAR,),
        "nocall_iso_date",
    ),
    (
        "Is Celsius an SI derived unit of temperature?",
        "Yes, degrees Celsius is an SI derived unit shifted by 273.15 from the kelvin scale.",
        (_DECL_CONVERT,),
        "nocall_celsius_si",
    ),
    (
        "How many grams are in one kilogram?",
        "There are exactly 1,000 grams in one kilogram.",
        (_DECL_CONVERT,),
        "nocall_kg_grams",
    ),
    (
        "What does a safety stock buffer protect against?",
        "Safety stock buffers against unexpected demand spikes or supplier lead-time delays.",
        (_DECL_INVENTORY,),
        "nocall_safety_stock",
    ),
    (
        "What is the range of a dataset?",
        "The range of a dataset is the difference between its maximum and minimum values.",
        (_DECL_STATS,),
        "nocall_range_def",
    ),
)


def _make_clarification_or_no_call(rng: random.Random, idx: int) -> LocalToolExample:
    sys_text = rng.choice(_SYSTEM_PROMPTS)
    user_q, asst_a, req_tools, fam = _CLARIFY_AND_NOCALL_CASES[idx % len(_CLARIFY_AND_NOCALL_CASES)]
    conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content=sys_text, tools=_pick_tools(rng, req_tools)),
            ChatTurn(role="user", content=user_q),
            ChatTurn(role="assistant", content=asst_a),
        )
    )
    return LocalToolExample(f"local_nocall_{idx}", fam, "no_call", conv)


def _make_recoverable_error(rng: random.Random, idx: int) -> LocalToolExample:
    sys_text = rng.choice(_SYSTEM_PROMPTS)
    real_sku = rng.choice(list(_INVENTORY.keys()))
    bad_sku = f"SKU-9{idx % 90 + 10}"
    c0 = ToolCall(id="c0", name="lookup_inventory", arguments={"sku": bad_sku})
    r0 = ToolResponse(id="c0", name="lookup_inventory", content=_exec_inventory(bad_sku))
    c1 = ToolCall(id="c1", name="lookup_inventory", arguments={"sku": real_sku})
    r1 = ToolResponse(id="c1", name="lookup_inventory", content=_exec_inventory(real_sku))
    assert isinstance(r1.content, dict)  # noqa: S101
    conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content=sys_text, tools=_pick_tools(rng, (_DECL_INVENTORY,))),
            ChatTurn(
                role="user",
                content=f"Look up {bad_sku}; if that code is missing, check fallback {real_sku}.",
            ),
            ChatTurn(role="assistant", tool_calls=(c0,)),
            ChatTurn(role="tool", tool_responses=(r0,)),
            ChatTurn(role="assistant", tool_calls=(c1,)),
            ChatTurn(role="tool", tool_responses=(r1,)),
            ChatTurn(
                role="assistant",
                content=(
                    f"{bad_sku} was not found in inventory. The fallback {real_sku} "
                    f"({r1.content['name']}) has {r1.content['stock']} units at "
                    f"${r1.content['unit_price']:.2f} each."
                ),
            ),
        )
    )
    return LocalToolExample(f"local_err_{idx}", f"recoverable_sku_{real_sku}", "recoverable_error", conv)


def generate_local_tool_loops(*, seed: int = 42, count: int = 2_000) -> Iterator[LocalToolExample]:
    """Yield `count` deterministic verified tool-loop fixtures with 70/15/10/5 category shares."""
    if count <= 0:
        return
    rng = random.Random(seed)  # noqa: S311
    for idx in range(count):
        bucket = idx % 20
        if bucket < 14:
            yield _make_single_call(rng, idx)
        elif bucket < 17:
            yield _make_multi_call(rng, idx)
        elif bucket < 19:
            yield _make_clarification_or_no_call(rng, idx)
        else:
            yield _make_recoverable_error(rng, idx)
