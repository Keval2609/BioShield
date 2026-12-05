from unittest.mock import Mock, patch

import pytest
import requests

from src.ui_helpers import AdvisoryClientError, EXAMPLE_QUERIES, api_request


def test_example_queries_contains_three_distinct_presets():
    """Verify the 3 required demo mode example queries exist with required fields."""
    assert len(EXAMPLE_QUERIES) == 3

    keys = list(EXAMPLE_QUERIES.keys())
    for key in keys:
        preset = EXAMPLE_QUERIES[key]
        assert "crop" in preset
        assert "problem" in preset
        assert "approach" in preset
        assert "question" in preset
        assert preset["approach"] in ["Natural farming", "Organic farming", "Sustainable/IPM"]


@pytest.mark.parametrize("code,expected", [(401, "ADVISORY_API_TOKEN"), (503, "busy"),
                                          (504, "timed out"), (429, "Retry after 12 seconds")])
def test_api_errors(code, expected):
    response = Mock(status_code=code, headers={"Retry-After": "12"})
    with patch("requests.post", return_value=response) as post:
        with pytest.raises(AdvisoryClientError, match=expected):
            api_request("http://api", "/v1/advisory", token="test", payload={"query": "test"})
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test"
    assert post.call_args.kwargs["timeout"] > 60


def test_unavailable_api():
    with patch("requests.get", side_effect=requests.ConnectionError):
        with pytest.raises(AdvisoryClientError, match="service availability"):
            api_request("http://api", "/readyz")
