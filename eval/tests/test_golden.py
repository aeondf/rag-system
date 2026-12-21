from rag_eval.golden import Evidence


def test_quote_is_found_through_markup() -> None:
    evidence = Evidence(slug="1706.03762", quotes=["32 5.01 25.4"])

    assert evidence.is_in("<tr><td>32</td><td></td><td>**5.01**</td>\n<td>25.4</td></tr>")


def test_quote_does_not_match_part_of_a_number() -> None:
    evidence = Evidence(slug="1706.03762", quotes=["15% of tokens"])

    assert not evidence.is_in("we mask 115% of tokens")
