import re


def cited_numbers(answer: str, sources_count: int) -> list[int]:
    numbers = [int(number) for number in re.findall(r"\[(\d+)\]", answer)]
    # dict.fromkeys убирает повторы и сохраняет порядок. Номера вне диапазона модель выдумала.
    return [number for number in dict.fromkeys(numbers) if 1 <= number <= sources_count]
