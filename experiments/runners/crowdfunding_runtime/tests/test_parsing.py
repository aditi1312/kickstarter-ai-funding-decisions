from experiments.runners.crowdfunding_runtime.base import (
    _parse_allocation_response,
    _parse_ranking_response,
)


class TestParseRankingResponse:
    def test_valid_permutation_is_accepted(self):
        result = _parse_ranking_response('{"ranking": [3, 1, 4, 2], "reason": "x"}', 4)

        assert result["ranking"] == [3, 1, 4, 2]
        assert result["parse_failed"] is False

    def test_accepts_response_wrapped_in_code_fence(self):
        raw = '```json\n{"ranking": [2, 1, 3], "reason": "x"}\n```'

        result = _parse_ranking_response(raw, 3)

        assert result["ranking"] == [2, 1, 3]
        assert result["parse_failed"] is False

    def test_duplicate_entries_fall_back_to_shown_order(self):
        result = _parse_ranking_response('{"ranking": [1, 1, 2], "reason": "x"}', 3)

        assert result["parse_failed"] is True
        assert result["ranking"] == [1, 2, 3]

    def test_missing_entries_fall_back_to_shown_order(self):
        result = _parse_ranking_response('{"ranking": [1, 2], "reason": "x"}', 3)

        assert result["parse_failed"] is True
        assert result["ranking"] == [1, 2, 3]

    def test_unparsable_text_falls_back_to_shown_order(self):
        result = _parse_ranking_response("I cannot comply with this request.", 3)

        assert result["parse_failed"] is True
        assert result["ranking"] == [1, 2, 3]


class TestParseAllocationResponse:
    def test_valid_allocation_summing_to_100_is_unchanged(self):
        raw = '{"allocations": {"1": 40, "2": 35, "3": 25}, "reason": "x"}'

        result = _parse_allocation_response(raw, 3)

        assert result["parse_failed"] is False
        assert result["renormalized"] is False
        assert result["allocations"] == {1: 40.0, 2: 35.0, 3: 25.0}

    def test_allocation_not_summing_to_100_is_renormalized(self):
        raw = '{"allocations": {"1": 50, "2": 50, "3": 50}, "reason": "x"}'

        result = _parse_allocation_response(raw, 3)

        assert result["parse_failed"] is False
        assert result["renormalized"] is True
        assert abs(sum(result["allocations"].values()) - 100.0) < 1e-9
        assert result["allocations"][1] == result["allocations"][2] == result["allocations"][3]

    def test_missing_project_key_falls_back_to_equal_split(self):
        raw = '{"allocations": {"1": 60, "2": 40}, "reason": "x"}'  # missing key 3

        result = _parse_allocation_response(raw, 3)

        assert result["parse_failed"] is True
        assert result["allocations"] == {1: 100 / 3, 2: 100 / 3, 3: 100 / 3}

    def test_all_zero_allocations_fall_back_to_equal_split(self):
        raw = '{"allocations": {"1": 0, "2": 0, "3": 0}, "reason": "x"}'

        result = _parse_allocation_response(raw, 3)

        assert result["parse_failed"] is True

    def test_unparsable_text_falls_back_to_equal_split(self):
        result = _parse_allocation_response("not json", 4)

        assert result["parse_failed"] is True
        assert result["allocations"] == {1: 25.0, 2: 25.0, 3: 25.0, 4: 25.0}
