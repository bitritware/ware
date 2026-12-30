#!/usr/bin/env python3
"""Independent, standard-library verification for the TRIA G3 unary system T3.

Domain order: T=-1, O=0, I=+1.
Function vectors: (f(T), f(O), f(I)).
0t digits: 0 -> 0, 1 -> +1, 2 -> -1.
Every ANT, NOT, or ROT application has unit composition cost.
"""
from collections import Counter, deque
from itertools import combinations_with_replacement

D = (-1, 0, 1)
IDENTITY = D
GENERATORS = {
    "ANT": (1, 0, -1),
    "NOT": (1, 1, 0),
    "ROT": (0, 1, -1),
}
DIGIT_VALUE = {"0": 0, "1": 1, "2": -1}
EXPECTED_GENERATORS = {
    "ANT": ((1, 0, -1), 8, "102"),
    "NOT": ((1, 1, 0), 12, "110"),
    "ROT": ((0, 1, -1), 2, "012"),
}

# One shortest expression for each unary map, keyed by F(T)F(O)F(I).
EXPRESSIONS = {
    "201": "B",
    "012": "ROT(B)",
    "102": "ANT(B)",
    "021": "ANT(ROT(B))",
    "120": "ROT(ROT(B))",
    "210": "ROT(ANT(B))",
    "110": "NOT(B)",
    "001": "NOT(NOT(B))",
    "011": "NOT(ANT(B))",
    "101": "NOT(ROT(B))",
    "220": "ANT(NOT(B))",
    "221": "ROT(NOT(B))",
    "002": "ROT(ROT(NOT(B)))",
    "010": "NOT(NOT(ROT(B)))",
    "022": "ANT(NOT(ANT(B)))",
    "100": "NOT(NOT(ANT(B)))",
    "112": "ANT(ROT(NOT(B)))",
    "122": "ROT(NOT(ANT(B)))",
    "202": "ANT(NOT(ROT(B)))",
    "212": "ROT(NOT(ROT(B)))",
    "020": "ROT(ROT(NOT(ROT(B))))",
    "121": "ANT(ROT(NOT(ROT(B))))",
    "200": "ROT(ROT(NOT(ANT(B))))",
    "211": "ANT(ROT(NOT(ANT(B))))",
    "111": "NOT(ANT(NOT(B)))",
    "000": "NOT(NOT(ANT(NOT(B))))",
    "222": "ANT(NOT(ANT(NOT(B))))",
}


def compose(outer, inner):
    """Return outer o inner."""
    index = {value: i for i, value in enumerate(D)}
    return tuple(outer[index[value]] for value in inner)


def parse_expression(expr):
    expr = expr.strip()
    if expr == "B":
        return IDENTITY
    name, separator, tail = expr.partition("(")
    if not separator or not tail.endswith(")") or name not in GENERATORS:
        raise ValueError(f"Invalid expression: {expr!r}")
    return compose(GENERATORS[name], parse_expression(tail[:-1]))


def function_from_word(word):
    if len(word) != 3 or any(ch not in DIGIT_VALUE for ch in word):
        raise ValueError(f"Invalid 0t word: {word!r}")
    return tuple(DIGIT_VALUE[ch] for ch in word)


def g3id(function):
    return 9 * function[0] + 3 * function[1] + function[2]


def word_from_function(function):
    inverse = {value: digit for digit, value in DIGIT_VALUE.items()}
    return "".join(inverse[value] for value in function)


def closure(generators):
    seen = {IDENTITY}
    queue = deque([IDENTITY])
    while queue:
        current = queue.popleft()
        for generator in generators:
            candidate = compose(generator, current)
            if candidate not in seen:
                seen.add(candidate)
                queue.append(candidate)
    return seen


def main():
    # Check the published generator vectors and their G3ID/0t representations.
    for name, (expected_vector, expected_id, expected_word) in EXPECTED_GENERATORS.items():
        function = GENERATORS[name]
        assert function == expected_vector, (name, function, expected_vector)
        assert g3id(function) == expected_id, (name, g3id(function), expected_id)
        assert word_from_function(function) == expected_word, (
            name, word_from_function(function), expected_word
        )

    # Compute the complete generated monoid and shortest composition distances.
    distance = {IDENTITY: 0}
    queue = deque([IDENTITY])
    while queue:
        current = queue.popleft()
        for generator in GENERATORS.values():
            candidate = compose(generator, current)
            if candidate not in distance:
                distance[candidate] = distance[current] + 1
                queue.append(candidate)

    assert len(distance) == 27, f"Expected 27 maps, got {len(distance)}"
    ranks = Counter(len(set(function)) for function in distance)
    assert ranks == {3: 6, 2: 18, 1: 3}, ranks

    depth_counts = Counter(distance.values())
    histogram = [depth_counts[d] for d in range(5)]
    total_depth = sum(depth * count for depth, count in depth_counts.items())
    assert histogram == [1, 3, 8, 9, 6], histogram
    assert total_depth == 70, total_depth
    assert max(distance.values()) == 4

    # Verify all published expressions and their shortest lengths.
    assert len(EXPRESSIONS) == 27
    assert len({function_from_word(word) for word in EXPRESSIONS}) == 27
    for word, expression in EXPRESSIONS.items():
        function = function_from_word(word)
        assert parse_expression(expression) == function, (word, expression)
        length = 0 if expression == "B" else expression.count("(")
        assert length == distance[function], (
            word, expression, length, distance[function]
        )

    # Exhaust all 378 unordered pairs of fixed unary maps (repetition allowed).
    all_maps = sorted(distance)
    pair_count = 0
    pair_closure_sizes = []
    for first, second in combinations_with_replacement(all_maps, 2):
        pair_count += 1
        size = len(closure((first, second)))
        assert size < 27, (first, second, size)
        pair_closure_sizes.append(size)
    assert pair_count == 378, pair_count
    max_two_generator_closure = max(pair_closure_sizes)

    # Five PASS records are consumed by the repository-wide run_all.py runner.
    print("PASS G3/T3 generator encodings and closure -- 3 generators; 27/27 maps")
    print("PASS G3/T3 rank profile -- 6/18/3 (rank 3/2/1)")
    print(f"PASS G3/T3 shortest distances -- histogram {histogram}; "
          f"total {total_depth}; maximum {max(distance.values())}")
    print("PASS G3/T3 expressions -- 27/27 values and minimum lengths")
    print(f"PASS G3/T3 two-generator lower bound -- {pair_count} pairs; "
          f"maximum closure {max_two_generator_closure}/27")

    print("G3/T3 verification: PASS")
    print(f"Generated maps: {len(distance)}/27")
    print(f"Rank profile (rank 3, 2, 1): {ranks[3]}, {ranks[2]}, {ranks[1]}")
    print(f"Shortest-depth histogram (d=0..4): {histogram}")
    print(f"Total minimum composition length: {total_depth}")
    print(f"Mean minimum composition length: {total_depth}/27 = {total_depth / 27:.6f}")
    print(f"Maximum minimum composition length: {max(distance.values())}")
    print(f"Shortest expressions checked: {len(EXPRESSIONS)}/27")
    print("Two-generator exhaustive check: PASS (378 pairs; "
          f"largest closure {max_two_generator_closure})")
    print("\nG3ID  0t word  rank  depth  shortest expression")
    for word, expression in sorted(
        EXPRESSIONS.items(),
        key=lambda item: g3id(function_from_word(item[0]))
    ):
        function = function_from_word(word)
        value = g3id(function)
        print(f"{value:>4}  0t{word}    {len(set(function))}     "
              f"{distance[function]}    {expression}")


if __name__ == "__main__":
    main()
